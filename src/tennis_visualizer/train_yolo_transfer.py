"""Pretrained YOLO11s baseline with validation point-F1 checkpoint selection.

Run --smoke before the full job. Training never reads test annotations for
model selection. Use evaluate_yolo_points.py with a frozen threshold for test.
"""
from pathlib import Path
import argparse
import csv
import gc
import json
import os
import shutil
import time

os.environ.setdefault('YOLO_CONFIG_DIR', '/content/yolo_workspace/config')
import torch
from ultralytics import YOLO
from evaluate_yolo_points import evaluate

WORKSPACE = Path('/content/yolo_workspace')
DATASET = Path('/content/tennis_yolo')
DRIVE = Path('/content/drive/MyDrive/datasets/tennis_dataset/yolo_run_01')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def copy_atomic(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+'.tmp')
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def main(smoke=False, resume=False, epochs=20, batch=4, smoke_name='smoke',
         run_name='baseline', initial_checkpoint=None, lr0=.001, warmup_epochs=2.,
         point_patience=7, minimum_epochs=10, warmup_bias_lr=.1):
    if not smoke_name.isidentifier():
        raise ValueError('Smoke name must be an identifier')
    if not run_name.isidentifier():
        raise ValueError('Run name must be an identifier')
    mode = smoke_name if smoke else run_name
    drive = DRIVE if run_name=='baseline' else DRIVE/run_name
    if not smoke: drive.mkdir(parents=True,exist_ok=True)
    progress_path = WORKSPACE/f'{mode}_status.json'
    began = time.time()
    epoch_started = began
    batch_count = 0
    history_path = WORKSPACE/('point_history.json' if run_name=='baseline' else f'{run_name}_point_history.json')
    history = json.loads(history_path.read_text()) if resume and history_path.exists() else []
    best_f1 = max((entry['selected']['f1'] for entry in history), default=-1.)
    best_epoch = max((entry['epoch'] for entry in history if entry['selected']['f1']==best_f1), default=0)
    state = dict(stage='starting', mode=mode, timestamp=time.time(), batch=batch,
                 max_epochs=epochs, pretrained='yolo11s.pt', imgsz=1280)
    def status(stage, **values):
        state.update(stage=stage, timestamp=time.time(), **values)
        atomic_json(progress_path, state)
        if not smoke:
            atomic_json(drive/'progress.json', state)
            if run_name!='baseline':
                shared=dict(state,stage='refinement_'+stage)
                baseline_selection=json.loads((DRIVE/'selected_validation.json').read_text())
                if shared.get('best_point_f1',-1)<baseline_selection['selected']['f1']:
                    shared['phase_best_point_f1']=shared.get('best_point_f1')
                    shared['best_point_f1']=baseline_selection['selected']['f1']
                    shared['best_point_epoch']=baseline_selection['epoch']
                atomic_json(WORKSPACE/'baseline_status.json',shared)
    if not smoke and not drive.is_dir():
        raise RuntimeError('Persistent Drive run directory is required')
    if not resume and (WORKSPACE/'runs'/mode/'weights'/'last.pt').exists():
        raise RuntimeError('Run already has weights. Resume explicitly or choose a fresh run directory.')
    data = DATASET/'data.yaml'
    if smoke:
        with (DATASET/'frame_manifest.csv').open(newline='') as file:
            manifest = list(csv.DictReader(file))
        for split, limit in [('train',256), ('val',64)]:
            eligible = [r for r in manifest if r['split']==split and r['used_for_yolo']=='True']
            # Uniform coverage across the split rather than a single opening rally.
            selected = [eligible[i*len(eligible)//limit] for i in range(limit)]
            (WORKSPACE/f'smoke_{split}.txt').write_text('\n'.join(str(DATASET/r['image_relative']) for r in selected)+'\n')
        data = WORKSPACE/'smoke_data.yaml'
        data.write_text(f'path: {DATASET}\ntrain: {WORKSPACE}/smoke_train.txt\nval: {WORKSPACE}/smoke_val.txt\nnames:\n  0: tennis_ball\n')
    checkpoint = WORKSPACE/'runs'/mode/'weights'/'last.pt' if resume else Path(initial_checkpoint) if initial_checkpoint else WORKSPACE/'yolo11s.pt'
    model = YOLO(str(checkpoint))
    first_key = 'model.0.conv.weight'
    initial_conv = model.model.state_dict()[first_key].detach().cpu().clone()
    if not resume and initial_checkpoint is None:
        assert model.model.nc == 80 and model.names[32] == 'sports ball'
    elif not resume:
        assert model.model.nc == 1 and model.names[0] == 'tennis_ball'
    def pretrain_end(trainer):
        actual = trainer.model.state_dict()[first_key].detach().cpu()
        if not torch.equal(actual, initial_conv):
            raise RuntimeError('Pretrained backbone transfer verification failed')
        train_images, val_images = len(trainer.train_loader.dataset), len(trainer.test_loader.dataset)
        if (train_images, val_images) != ((256,64) if smoke else (19938,4631)):
            raise RuntimeError(f'YOLO loader changed audited image counts: {train_images}, {val_images}')
        proof = dict(initialization=('checkpoint: '+str(checkpoint)) if initial_checkpoint else 'official COCO yolo11s.pt' if not resume else 'resume checkpoint',
                     first_convolution_equal_before_optimizer_step=True,
                     target_classes=trainer.data['nc'], imgsz=trainer.args.imgsz,
                     actual_batch=trainer.batch_size, train_images=train_images, val_images=val_images)
        atomic_json(WORKSPACE/f'{mode}_transfer_verification.json', proof)
        if not smoke:
            atomic_json(drive/'transfer_verification.json', proof)
        print('TRANSFER VERIFIED:', json.dumps(proof), flush=True)
    def epoch_start(trainer):
        nonlocal epoch_started, batch_count
        epoch_started, batch_count = time.time(), 0
        status('training', epoch=trainer.epoch+1, batches_done=0,
               batches_total=len(trainer.train_loader), actual_batch=trainer.batch_size)
    def batch_end(trainer):
        nonlocal batch_count
        batch_count += 1
        if batch_count==10 or batch_count%100==0:
            elapsed = time.time()-epoch_started
            total = len(trainer.train_loader)
            status('training', batches_done=batch_count, batches_total=total,
                   epoch_train_minutes_estimate=elapsed/batch_count*total/60,
                   peak_vram_gib=torch.cuda.max_memory_reserved()/2**30)
    def model_saved(trainer):
        nonlocal best_f1, best_epoch
        if smoke:
            return
        epoch = trainer.epoch+1
        status('validation_point_metrics', epoch=epoch)
        evaluation_dir=WORKSPACE/(f'val_epoch_{epoch:02d}' if run_name=='baseline' else f'{run_name}_val_epoch_{epoch:02d}')
        report = evaluate(trainer.last, DATASET, 'val', evaluation_dir, batch=batch)
        report['epoch'] = epoch
        report['phase'] = run_name
        report['native_metrics'] = {k: float(v) for k,v in trainer.metrics.items()}
        history.append(report)
        atomic_json(history_path, history)
        atomic_json(drive/'point_history.json', history)
        copy_atomic(trainer.last, drive/'weights'/'last.pt')
        if trainer.best.exists():
            copy_atomic(trainer.best, drive/'weights'/'best_native_map.pt')
        for name in ['args.yaml', 'results.csv']:
            if (trainer.save_dir/name).exists():
                copy_atomic(trainer.save_dir/name, drive/name)
        if report['selected']['f1'] > best_f1:
            best_f1, best_epoch = report['selected']['f1'], epoch
            copy_atomic(trainer.last, WORKSPACE/('best_point_f1.pt' if run_name=='baseline' else f'{run_name}_best_point_f1.pt'))
            copy_atomic(trainer.last, drive/'weights'/'best_point_f1.pt')
            atomic_json(drive/'selected_validation.json', report)
            copy_atomic(evaluation_dir/'val_points.csv', drive/'best_val_points.csv')
        status('epoch_complete', epoch=epoch, point_f1=report['selected']['f1'],
               best_point_f1=best_f1, best_point_epoch=best_epoch,
               selected_threshold=report['selected']['threshold'])
        # Match stopping to the user's point-localization task, with enough
        # room for warmup and ordinary validation fluctuations.
        if epoch >= minimum_epochs and epoch-best_epoch >= point_patience:
            trainer.stop = True
            print(f'Early stop: validation point F1 did not improve for {point_patience} epochs.', flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    def train_epoch_end(trainer):
        status('native_validation', epoch_train_seconds=time.time()-epoch_started,
               images_per_second=len(trainer.train_loader.dataset)/(time.time()-epoch_started))
    model.add_callback('on_pretrain_routine_end', pretrain_end)
    model.add_callback('on_train_epoch_start', epoch_start)
    model.add_callback('on_train_batch_end', batch_end)
    model.add_callback('on_train_epoch_end', train_epoch_end)
    model.add_callback('on_model_save', model_saved)
    try:
        status('preparing_training')
        if resume:
            model.train(resume=True, device=0, workers=2)
        else:
            model.train(data=str(data), epochs=1 if smoke else epochs, imgsz=1280,
                        batch=batch, device=0, workers=2, pretrained=True, amp=True,
                        optimizer='AdamW', lr0=lr0, lrf=.01, cos_lr=True,
                        warmup_epochs=0 if smoke else warmup_epochs, patience=0,
                        warmup_bias_lr=warmup_bias_lr,
                        rect=True, mosaic=0., close_mosaic=0, mixup=0., copy_paste=0.,
                        degrees=0., translate=.05, scale=.1, shear=0., perspective=0.,
                        flipud=0., fliplr=.5, hsv_h=.015, hsv_s=.3, hsv_v=.2,
                        seed=42, deterministic=True, cache=False, save=True,
                        save_period=-1, plots=True, project=str(WORKSPACE/'runs'),
                        name=mode, exist_ok=True)
        status('complete', elapsed_minutes=(time.time()-began)/60,
               peak_vram_gib=torch.cuda.max_memory_reserved()/2**30)
    except Exception as error:
        status('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--smoke-name', default='smoke')
    parser.add_argument('--run-name',default='baseline')
    parser.add_argument('--initial-checkpoint')
    parser.add_argument('--lr0',type=float,default=.001)
    parser.add_argument('--warmup-epochs',type=float,default=2.)
    parser.add_argument('--point-patience',type=int,default=7)
    parser.add_argument('--minimum-epochs',type=int,default=10)
    parser.add_argument('--warmup-bias-lr',type=float,default=.1)
    main(**vars(parser.parse_args()))

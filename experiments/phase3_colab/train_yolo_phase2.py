"""Visible YOLO probe with mild blur, epoch backups and validation-only selection."""
from pathlib import Path
import argparse,csv,gc,hashlib,json,os,shutil,sys,time
os.environ.setdefault('YOLO_CONFIG_DIR','/content/yolo_workspace/config')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE','1')
import albumentations as A
import torch
from ultralytics import YOLO
sys.path.insert(0,'/content/yolo_workspace')
from evaluate_yolo_points import evaluate

ROOT=Path('/content/yolo_workspace')
DATA=Path('/content/tennis_yolo')
LOCAL=Path('/content/phase2_runs')
OWN=Path(os.environ.get('TENNIS_RUN_DIR','/content/drive/MyDrive/tennis_cv_experiments_v3'))
INITIAL=ROOT/'refine_low_lr_best_point_f1.pt'
INITIAL_SHA='e2d3b90939e73cb514867666bd6468039638ff61d11ac0bd284128a3a4c590c8'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def copy(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_suffix(destination.suffix+'.tmp');shutil.copy2(source,temp);temp.replace(destination)

def main(smoke=False,resume=False,epochs=3,batch=16,imgsz=1280):
    run='yolo_blur_scale_smoke' if smoke else 'yolo_blur_scale_v2'
    output=LOCAL/run;persistent=OWN/run
    assert OWN.parent.is_dir(), 'Mount Drive before training'
    output.mkdir(parents=True,exist_ok=True);persistent.mkdir(parents=True,exist_ok=True)
    with INITIAL.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==INITIAL_SHA
    baseline=max(json.loads((ROOT/'refine_low_lr_point_history.json').read_text()),key=lambda r:r['selected']['f1'])
    assert baseline['epoch']==3
    history_path=output/'history.json'
    history=json.loads(history_path.read_text()) if resume and history_path.exists() else []
    best_f1=max([baseline['selected']['f1']]+[h['selected']['f1'] for h in history])
    best_epoch=max([0]+[h['epoch'] for h in history if h['selected']['f1']==best_f1])
    weights=output/'weights'
    if not resume:
        assert not (weights/'last.pt').exists(), 'Existing run: use --resume'
        copy(INITIAL,weights/'best.pt');copy(INITIAL,persistent/'weights/best.pt')
        for p in [output/'selected_validation.json',persistent/'selected_validation.json']:
            write(p,dict(baseline,phase_epoch=0,baseline_retained=True,checkpoint=str(INITIAL)))
    checkpoint=weights/'last.pt' if resume else INITIAL
    augmentations=[A.MotionBlur(blur_limit=(3,3),p=.15),
                   A.ImageCompression(quality_range=(75,100),p=.10)]
    config=dict(run_name=run,initial_checkpoint=str(INITIAL),initial_sha256=INITIAL_SHA,
        initial_phase1_epoch=3,epochs=1 if smoke else epochs,batch=batch,imgsz=imgsz,
        optimizer='AdamW',lr0=5e-5,warmup_epochs=.5,scale=.2,
        augmentations=[A.to_dict(t) for t in augmentations],
        selection='validation point F1; retain original if none improves; archive all epochs for association comparison',
        test_used=False)
    for p in [output/'config.json',persistent/'config.json']:write(p,config)
    def status(stage,**fields):
        value=dict(stage=stage,model='yolo',run_name=run,timestamp=time.time(),**fields)
        for p in [output/'status.json',persistent/'status.json',LOCAL/'current_status.json']:write(p,value)
    if resume and not smoke:
        # The VM can disappear after saving weights but before point validation.
        # Finish every missing validation before resuming native epoch counters.
        known_epochs={entry['epoch'] for entry in history}
        for archive in sorted(weights.glob('epoch*.pt')):
            epoch=int(archive.stem.removeprefix('epoch'))
            if epoch in known_epochs:continue
            status('recovering_pending_validation',epoch=epoch,best_f1=best_f1)
            print('RECOVER_PENDING_VALIDATION',epoch,str(archive),flush=True)
            report=evaluate(archive,DATA,'val',output/f'val_epoch{epoch:02}',imgsz=imgsz,batch=min(8,batch))
            report.update(epoch=epoch,phase=run)
            history.append(report);history.sort(key=lambda entry:entry['epoch'])
            for p in [history_path,persistent/'history.json']:write(p,history)
            for source in (output/f'val_epoch{epoch:02}').iterdir():
                if source.is_file():copy(source,persistent/f'val_epoch{epoch:02}'/source.name)
            if report['selected']['f1']>best_f1:
                best_f1=report['selected']['f1'];best_epoch=epoch
                copy(archive,weights/'best.pt');copy(archive,persistent/'weights/best.pt')
                for p in [output/'selected_validation.json',persistent/'selected_validation.json']:
                    write(p,dict(report,phase_epoch=epoch,baseline_retained=False))
            print('RECOVERED_EPOCH_POINT_F1',epoch,report['selected']['f1'],'best',best_f1,flush=True)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved.get('optimizer') is not None and saved.get('scaler') is not None, 'Resume needs native optimizer/scaler'
        completed_epoch=int(saved['epoch'])+1
        assert completed_epoch>=1
        del saved
        if completed_epoch>=epochs:
            status('complete',completed_epochs=completed_epoch,best_f1=best_f1,best_epoch=best_epoch,
                   improved_over_baseline=best_f1>baseline['selected']['f1'])
            return
    data=DATA/'data.yaml'
    if smoke:
        with (DATA/'frame_manifest.csv').open(newline='') as f:manifest=list(csv.DictReader(f))
        for split,count in [('train',64),('val',32)]:
            rows=[r for r in manifest if r['split']==split and r['used_for_yolo']=='True']
            sample=[rows[i*len(rows)//count] for i in range(count)]
            (output/f'{split}.txt').write_text('\n'.join(str(DATA/r['image_relative']) for r in sample)+'\n')
        data=output/'data.yaml'
        data.write_text(f'path: {DATA}\ntrain: {output}/train.txt\nval: {output}/val.txt\nnames:\n  0: tennis_ball\n')
    model=YOLO(str(checkpoint))
    first=model.model.state_dict()['model.0.conv.weight'].detach().cpu().clone()
    batches=0;began=time.time()
    def preflight(trainer):
        assert torch.equal(first,trainer.model.state_dict()['model.0.conv.weight'].detach().cpu())
        counts=(len(trainer.train_loader.dataset),len(trainer.test_loader.dataset))
        assert counts==((64,32) if smoke else (19938,4631)),counts
        transform_list=trainer.train_loader.dataset.transforms.transforms
        custom=[t for t in transform_list if t.__class__.__name__=='Albumentations']
        assert len(custom)==1 and custom[0].transform is not None, 'Albumentations initialization failed'
        applied=custom[0].transform.transforms
        assert any(type(t).__name__=='MotionBlur' and t.p==.15 for t in applied)
        proof=dict(backbone_equal_before_optimizer_step=True,train_images=counts[0],val_images=counts[1],
            motion_blur_installed=True,augmentations=[str(t) for t in applied],imgsz=trainer.args.imgsz,batch=trainer.batch_size)
        write(persistent/'transfer_verification.json',proof)
        print('PREFLIGHT_VERIFIED',json.dumps(proof),flush=True)
    def epoch_start(trainer):
        nonlocal batches
        batches=0
        status('training',epoch=trainer.epoch+1,epochs=trainer.epochs,batches_done=0,
               batches_total=len(trainer.train_loader),best_f1=best_f1)
    def batch_end(trainer):
        nonlocal batches
        batches+=1
        if batches==10 or batches%100==0:
            status('training',epoch=trainer.epoch+1,epochs=trainer.epochs,batches_done=batches,
                   batches_total=len(trainer.train_loader),best_f1=best_f1)
    def save_epoch(trainer):
        nonlocal best_f1,best_epoch
        epoch=trainer.epoch+1
        # Preserve native optimizer/scaler before Ultralytics final_eval strips them.
        archive=weights/f'epoch{epoch:02}.pt'
        copy(trainer.last,archive);copy(archive,persistent/'weights'/archive.name)
        copy(archive,weights/'last.pt');copy(archive,persistent/'weights/last.pt')
        status('checkpoint_saved_validation',epoch=epoch,checkpoint=str(archive),best_f1=best_f1)
        if not smoke:
            report=evaluate(archive,DATA,'val',output/f'val_epoch{epoch:02}',imgsz=imgsz,batch=min(8,batch))
            report.update(epoch=epoch,phase=run)
            history.append(report)
            for p in [history_path,persistent/'history.json']:write(p,history)
            for source in (output/f'val_epoch{epoch:02}').iterdir():
                if source.is_file():copy(source,persistent/f'val_epoch{epoch:02}'/source.name)
            if report['selected']['f1']>best_f1:
                best_f1=report['selected']['f1'];best_epoch=epoch
                copy(archive,weights/'best.pt');copy(archive,persistent/'weights/best.pt')
                for p in [output/'selected_validation.json',persistent/'selected_validation.json']:
                    write(p,dict(report,phase_epoch=epoch,baseline_retained=False))
            print('EPOCH_POINT_F1',epoch,report['selected']['f1'],'best',best_f1,flush=True)
        status('epoch_complete',epoch=epoch,best_f1=best_f1,best_epoch=best_epoch)
        gc.collect();torch.cuda.empty_cache()
    model.add_callback('on_pretrain_routine_end',preflight)
    model.add_callback('on_train_epoch_start',epoch_start)
    model.add_callback('on_train_batch_end',batch_end)
    model.add_callback('on_model_save',save_epoch)
    try:
        status('preparing_training',best_f1=best_f1)
        if resume:
            # Recovery inspects archived validation reports before resuming.
            model.train(resume=True,device=0,workers=2,augmentations=augmentations)
        else:
            model.train(data=str(data),epochs=1 if smoke else epochs,imgsz=imgsz,batch=batch,
                device=0,workers=2,pretrained=True,amp=True,optimizer='AdamW',lr0=5e-5,
                lrf=.1,cos_lr=True,warmup_epochs=0 if smoke else .5,warmup_bias_lr=0.,
                patience=0,rect=True,mosaic=0.,close_mosaic=0,mixup=0.,copy_paste=0.,
                degrees=0.,translate=.05,scale=.2,shear=0.,perspective=0.,flipud=0.,fliplr=.5,
                hsv_h=.015,hsv_s=.3,hsv_v=.2,augmentations=augmentations,
                seed=42,deterministic=True,cache=False,save=True,save_period=-1,plots=smoke,
                project=str(LOCAL/'ultralytics'),name=run,exist_ok=True)
        status('complete',completed_epochs=1 if smoke else epochs,best_f1=best_f1,best_epoch=best_epoch,
               improved_over_baseline=best_f1>baseline['selected']['f1'],elapsed_seconds=time.time()-began)
    except Exception as error:
        status('failed',error=f'{type(error).__name__}: {error}',best_f1=best_f1)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--imgsz',type=int,default=1280)
    main(**vars(p.parse_args()))

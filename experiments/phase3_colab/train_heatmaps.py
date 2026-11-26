"""Foreground fine-tuning from audited checkpoints with cached RGB sequences."""
from pathlib import Path
import argparse,csv,json,math,os,random,shutil,sys,time
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,WeightedRandomSampler
from tqdm import tqdm
from models import load_model
from heatmap_data import load_records,make_sequences,CachedSequences
from evaluate_heatmaps import evaluate

OWN=Path('/content/drive/MyDrive/tennis_cv_experiments_v2')
LOCAL=Path('/content/phase2_runs')

def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
def atomic_copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(target.suffix+'.tmp');shutil.copy2(source,temp);temp.replace(target)
def loss_value(name,logits,targets):
    z=logits.float();y=targets.float()
    if name=='cnn':return F.binary_cross_entropy_with_logits(z,y,pos_weight=torch.tensor(100.,device=z.device))
    p=torch.sigmoid(z);bce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    return ((y*(1-p).square()+(1-y)*p.square())*bce).mean()

def amp_optimizer_step(loss,model,optimizer,scaler):
    """Skip an overflowing update and lower scaling before the next batch."""
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    parameters=[p for p in model.parameters() if p.grad is not None]
    norm=torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(p.grad.detach(),2) for p in parameters]),2)
    if not torch.isfinite(norm):
        # Do not clip, call optimizer.step, or change its momentum on this batch.
        old_scale=scaler.get_scale()
        scaler.update(new_scale=old_scale*.5)
        optimizer.zero_grad(set_to_none=True)
        return False,float(norm),old_scale
    torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True)
    scaler.step(optimizer);scaler.update()
    return True,float(norm),scaler.get_scale()

def choose_initial(name):
    reports=list((LOCAL/'baselines').glob(('cnn_*' if name=='cnn' else 'tracknet_original*')+'_val_metrics.json'))
    # Only audited pre-existing baselines can seed a fresh trial.
    wanted={'cnn_original_e05','cnn_prior_aug_e01'} if name=='cnn' else {'tracknet_original_e04'}
    choices=[json.loads(p.read_text()) for p in reports]
    choices=[r for r in choices if r['tag'] in wanted]
    assert choices,'Run baseline validation before fine-tuning'
    return max(choices,key=lambda r:r['selected']['f1'])

def train(name,run_name,epochs=3,batch=4,resume=False):
    assert run_name.isidentifier()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    output=LOCAL/run_name;persistent=OWN/run_name
    output.mkdir(parents=True,exist_ok=True);persistent.mkdir(parents=True,exist_ok=True)
    baseline=choose_initial(name)
    checkpoint=output/'weights/last.pt' if resume else Path(baseline['checkpoint'])
    assert resume or not (output/'weights/last.pt').exists(),'Use --resume for an existing run'
    model,saved=load_model(name,checkpoint,'cuda')
    model=model.to(memory_format=torch.channels_last)
    if name=='cnn':optimizer=torch.optim.Adam(model.parameters(),lr=5e-5)
    else:optimizer=torch.optim.Adadelta(model.parameters(),lr=.3,rho=.95,eps=1e-7)
    scaler=torch.amp.GradScaler('cuda')
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2)
    start=0;history=[];best_f1=baseline['selected']['f1'];best_epoch=0
    if resume:
        optimizer.load_state_dict(saved['optimizer_state_dict']);scaler.load_state_dict(saved['scaler_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict']);start=saved['epoch'];history=saved['history']
        best_f1=saved['best_f1'];best_epoch=saved['best_epoch']
        if 'torch_rng_state' in saved:torch.set_rng_state(saved['torch_rng_state'])
        if 'cuda_rng_state_all' in saved:torch.cuda.set_rng_state_all(saved['cuda_rng_state_all'])
        if saved.get('validation_pending'):
            print('Recovering pending validation for saved epoch',start,flush=True)
            report=evaluate(name,checkpoint,f'{run_name}_epoch{start:02}',batch=batch)
            history[-1].update(val_f1=report['selected']['f1'],val_precision=report['selected']['precision'],
                val_recall=report['selected']['recall'],val_threshold=report['selected']['threshold'])
            scheduler.step(history[-1]['val_f1'])
            improved=history[-1]['val_f1']>best_f1
            if improved:best_f1=history[-1]['val_f1'];best_epoch=start
            saved.update(validation_pending=False,history=history,best_f1=best_f1,best_epoch=best_epoch,
                optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),
                torch_rng_state=torch.get_rng_state(),cuda_rng_state_all=torch.cuda.get_rng_state_all())
            temp=checkpoint.with_suffix('.recovered.tmp');torch.save(saved,temp);temp.replace(checkpoint)
            atomic_copy(checkpoint,persistent/'weights/last.pt')
            if improved:
                atomic_copy(checkpoint,output/'weights/best.pt');atomic_copy(checkpoint,persistent/'weights/best.pt')
    else:
        atomic_copy(checkpoint,output/'weights/best.pt')
        atomic_copy(checkpoint,persistent/'weights/best.pt')
    del saved
    configuration=dict(model=name,run_name=run_name,initial_checkpoint=str(baseline['checkpoint']),
        baseline_val_f1=baseline['selected']['f1'],epochs=epochs,batch=batch,seed=42,input_size=[512,288],
        optimizer='Adam lr5e-5' if name=='cnn' else 'Adadelta lr0.3',optimizer_initialization='resume' if resume else 'fresh fine-tuning optimizer',
        loss='weighted BCE pos_weight100' if name=='cnn' else 'binary focal gamma2 mean',
        augmentation=dict(horizontal_flip=.5,brightness=[.85,1.15],contrast=[.85,1.15],motion_blur_probability=.15,
                          motion_blur_kernel=3,synchronized_three_frames=True),
        sampler=dict(blurred_sequence_weight=2.5,empty_target_weight=1.5,other_weight=1.),
        selection='validation point F1; keep original baseline if none improves',test_used=False,
        training_memory_format='channels_last',validation_memory_format='contiguous canonical',cudnn_benchmark=True,
        amp_overflow_policy='skip update, halve loss scale, stop after 3 consecutive or over 10 skips per epoch')
    for p in [output/'config.json',persistent/'config.json']:atomic_json(p,configuration)
    records=load_records();sequences=make_sequences(records,'train',training=True)
    dataset=CachedSequences(sequences,targets=True,augment=True)
    weights=torch.tensor([2.5 if any(r['status']=='blurred_visible' for r in s)
                          else 1.5 if s[-1]['status'] in {'fully_occluded','out_of_frame'} else 1. for s in sequences],dtype=torch.double)
    status_path=output/'status.json'
    def status(stage,**fields):
        value=dict(stage=stage,model=name,run_name=run_name,timestamp=time.time(),**fields)
        atomic_json(status_path,value);atomic_json(persistent/'status.json',value)
        atomic_json(LOCAL/'current_status.json',value)
    for epoch in range(start+1,epochs+1):
        generator=torch.Generator().manual_seed(42+epoch)
        sampler=WeightedRandomSampler(weights,len(sequences),replacement=True,generator=generator)
        loader=DataLoader(dataset,batch_size=batch,sampler=sampler,num_workers=2,pin_memory=True)
        model.train();total=0.;count=0;began=time.time();skipped=0;consecutive_skips=0
        status('training',epoch=epoch,epochs=epochs,best_f1=best_f1,batches_done=0,batches_total=len(loader))
        for step,(x,y,_) in enumerate(tqdm(loader,desc=f'{run_name}: train epoch {epoch}/{epochs}'),1):
            x=x.to('cuda',non_blocking=True,memory_format=torch.channels_last);y=y.to('cuda',non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):logits=model(x)
            loss=loss_value(name,logits,y)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            updated,grad_norm,scale=amp_optimizer_step(loss,model,optimizer,scaler)
            if not updated:
                skipped+=1;consecutive_skips+=1
                print('AMP_OVERFLOW_SKIPPED',json.dumps(dict(epoch=epoch,batch=step,
                    previous_scale=scale,new_scale=scaler.get_scale(),skipped_updates=skipped)),flush=True)
                if consecutive_skips>=3 or skipped>10:
                    raise RuntimeError('Repeated non-finite gradients; stopped without applying invalid updates')
                continue
            consecutive_skips=0
            total+=float(loss.detach())*len(x);count+=len(x)
            if step==10 or step%100==0:
                status('training',epoch=epoch,epochs=epochs,batches_done=step,batches_total=len(loader),
                       train_loss=total/count,sequences_per_second=count/(time.time()-began),best_f1=best_f1,
                       skipped_amp_updates=skipped)
        record=dict(epoch=epoch,train_loss=total/count,train_seconds=time.time()-began,skipped_amp_updates=skipped)
        payload=dict(epoch=epoch,model_name=name,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
            scaler_state_dict=scaler.state_dict(),scheduler_state_dict=scheduler.state_dict(),history=history+[record],
            config=configuration,best_f1=best_f1,best_epoch=best_epoch,torch_rng_state=torch.get_rng_state(),
            cuda_rng_state_all=torch.cuda.get_rng_state_all(),validation_pending=True)
        checkpoint=output/f'weights/epoch{epoch:02}.pt';checkpoint.parent.mkdir(exist_ok=True)
        torch.save(payload,checkpoint.with_suffix('.tmp'));checkpoint.with_suffix('.tmp').replace(checkpoint)
        atomic_copy(checkpoint,output/'weights/last.pt');atomic_copy(checkpoint,persistent/checkpoint.relative_to(output))
        atomic_copy(checkpoint,persistent/'weights/last.pt')
        status('checkpoint_saved_validation',epoch=epoch,checkpoint=str(checkpoint),best_f1=best_f1)
        torch.cuda.empty_cache()
        report=evaluate(name,checkpoint,f'{run_name}_epoch{epoch:02}',batch=batch)
        record.update(val_f1=report['selected']['f1'],val_precision=report['selected']['precision'],
                      val_recall=report['selected']['recall'],val_threshold=report['selected']['threshold'])
        history.append(record);scheduler.step(record['val_f1'])
        improved=record['val_f1']>best_f1
        if improved:
            best_f1=record['val_f1'];best_epoch=epoch
        payload.update(history=history,best_f1=best_f1,best_epoch=best_epoch,scheduler_state_dict=scheduler.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),validation_pending=False,
            torch_rng_state=torch.get_rng_state(),cuda_rng_state_all=torch.cuda.get_rng_state_all())
        temp=checkpoint.with_suffix('.tmp');torch.save(payload,temp);temp.replace(checkpoint)
        atomic_copy(checkpoint,output/'weights/last.pt');atomic_copy(checkpoint,persistent/'weights/last.pt')
        atomic_copy(checkpoint,persistent/checkpoint.relative_to(output))
        if improved:
            atomic_copy(checkpoint,output/'weights/best.pt');atomic_copy(checkpoint,persistent/'weights/best.pt')
        for p in [output/'history.json',persistent/'history.json']:atomic_json(p,history)
        print('EPOCH_COMPLETE',json.dumps(record),'best_f1',best_f1,flush=True)
        status('epoch_complete',epoch=epoch,best_f1=best_f1,best_epoch=best_epoch)
    status('complete',completed_epochs=epochs,best_f1=best_f1,best_epoch=best_epoch,
           improved_over_baseline=best_f1>baseline['selected']['f1'],best_checkpoint=str(persistent/'weights/best.pt'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['cnn','tracknet'],required=True)
    p.add_argument('--run-name',required=True);p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--resume',action='store_true')
    args=p.parse_args();train(args.model,args.run_name,args.epochs,args.batch,args.resume)

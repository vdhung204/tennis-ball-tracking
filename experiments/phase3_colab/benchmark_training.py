"""Check real-size AMP forward/backward and estimate GPU step throughput."""
from pathlib import Path
import argparse,json,time
import numpy as np,torch,cv2
from models import load_model
from heatmap_data import load_records,make_sequences,CachedSequences
from train_heatmaps import loss_value

p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=4)
p.add_argument('--channels-last',action='store_true');args=p.parse_args()
torch.set_num_threads(2);cv2.setNumThreads(1)
torch.backends.cudnn.benchmark=True
source=Path('/content/drive/MyDrive/datasets/tennis_dataset')
sequences=make_sequences(load_records(),'train',training=True)
dataset=CachedSequences(sequences,targets=True,augment=True)
samples=[dataset[i] for i in np.linspace(0,len(dataset)-1,args.batch,dtype=int)]
x=torch.stack([r[0] for r in samples]).cuda();y=torch.stack([r[1] for r in samples]).cuda()
if args.channels_last:x=x.contiguous(memory_format=torch.channels_last)
assert torch.isfinite(x).all() and x.min()>=0 and x.max()<=1 and y.sum()>0
results=[]
for name,path in [('cnn',source/'cnn_run_01/best.pt'),('tracknet',source/'tracknetv2_run_01/epoch04.pt')]:
    model,_=load_model(name,path,'cuda');model.train()
    if args.channels_last:model=model.to(memory_format=torch.channels_last)
    scaler=torch.amp.GradScaler('cuda');times=[];torch.cuda.reset_peak_memory_stats()
    for step in range(4):
        model.zero_grad(set_to_none=True);torch.cuda.synchronize();began=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.float16):prediction=model(x)
        loss=loss_value(name,prediction,y)
        assert prediction.shape==y.shape and torch.isfinite(loss)
        scaler.scale(loss).backward();torch.cuda.synchronize()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in model.parameters())
        if step:times.append(time.perf_counter()-began)
    seconds=float(np.median(times));rate=len(x)/seconds
    result=dict(model=name,batch=args.batch,channels_last=args.channels_last,cudnn_benchmark=True,
        step_seconds=seconds,sequences_per_second_gpu_only=rate,
        train_epoch_minutes_gpu_only=len(sequences)/rate/60,peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
        finite_output_loss_gradients=True,optimizer_steps_performed=0,
        note='GPU-only estimate excludes data loading, validation and checkpoint saving; benchmark clone is discarded.')
    results.append(result);print('TRAINING_BENCHMARK',json.dumps(result),flush=True)
    del model,scaler;torch.cuda.empty_cache()
out=Path('/content/drive/MyDrive/tennis_cv_experiments_v2/preflight')/f'training_benchmark_b{args.batch}_cl{int(args.channels_last)}.json'
out.write_text(json.dumps(results,indent=2))

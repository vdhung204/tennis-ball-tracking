"""Validation-only baseline audit with exact common frame mask and top-K peaks."""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys,time
import cv2,numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from models import load_model,ROOT
from heatmap_data import load_records,make_sequences,CachedSequences,CACHE,POSITIVE
sys.path.insert(0,str(ROOT))
from yolo_point_metrics import score_rows,select_validation_threshold

def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def features(x,y,hsv,delta):
    ys=slice(max(0,y-2),min(288,y+3));xs=slice(max(0,x-2),min(512,x+3))
    p=hsv[ys,xs]
    yellow=float(np.mean((p[:,:,0]>=18)&(p[:,:,0]<=48)&(p[:,:,1]>=40)&(p[:,:,2]>=100))) if p.size else 0.
    motion=float(delta[ys,xs].mean()/255) if delta is not None and delta[ys,xs].size else None
    return yellow,motion

def evaluate(name,checkpoint,tag,batch=8,split='val',threshold=None):
    assert split=='val' or threshold is not None,'Freeze validation threshold before test'
    out=Path('/content/phase2_runs/baselines');out.mkdir(parents=True,exist_ok=True)
    own=Path(os.environ.get('TENNIS_RUN_DIR','/content/drive/MyDrive/tennis_cv_experiments_v2'))/'baselines';own.mkdir(exist_ok=True)
    records=load_records();sequences=make_sequences(records,split)
    loader=DataLoader(CachedSequences(sequences),batch_size=batch,shuffle=False,num_workers=2,pin_memory=True)
    model,saved=load_model(name,checkpoint,device='cuda');model.eval();del saved
    images=np.load(CACHE/'rgb_uint8.npy',mmap_mode='r')
    rows=[];previous={};began=time.time();processed=0
    cache=out/f'{tag}_{split}.jsonl'
    with cache.open('w') as output,torch.inference_mode():
        for inputs,indexes in tqdm(loader,desc=f'{tag}: {split} inference'):
            with torch.autocast('cuda',dtype=torch.float16):logits=model(inputs.to('cuda',non_blocking=True))[:,2]
            p=torch.sigmoid(logits.float())
            flat=p.flatten(1);raw_conf,raw_idx=flat.max(1)
            local=torch.where((p==F.max_pool2d(p[:,None],11,1,5)[:,0])&(p>=.001),p,-torch.ones_like(p))
            peak_scores,peak_indexes=local.flatten(1).topk(64,dim=1)
            all_scores=peak_scores.cpu().numpy();all_indexes=peak_indexes.cpu().numpy()
            raw_conf=raw_conf.cpu().numpy();raw_idx=raw_idx.cpu().numpy()
            for j,index in enumerate(indexes.tolist()):
                record=sequences[index][-1]
                rgb=np.ascontiguousarray(images[record['index']].transpose(1,2,0))
                gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
                key=(record['video'],record['rally']);prior=previous.get(key)
                delta=cv2.absdiff(gray,prior[1]) if prior is not None and prior[0]+1==record['frame_id'] else None
                previous[key]=(record['frame_id'],gray)
                candidates=[]
                # Preserve the exact global argmax for raw-detector comparison.
                proposals=[(float(raw_conf[j]),int(raw_idx[j]))]+list(zip(all_scores[j],all_indexes[j]))
                for confidence,position in proposals:
                    if confidence<=0:continue
                    x,y=int(position)%512,int(position)//512
                    if any((x-c['x'])**2+(y-c['y'])**2<=25 for c in candidates):continue
                    yellow,motion=features(x,y,hsv,delta)
                    candidates.append(dict(x=float(x),y=float(y),confidence=float(confidence),w=1.,h=1.,yellow=yellow,motion=motion))
                    if len(candidates)>=20:break
                row={k:record[k] for k in ['split','video','rally','image_source','status','frame_id','width','height','comparison_eligible','gt_x','gt_y']}
                output.write(json.dumps(dict(row,candidates=candidates))+'\n')
                if record['comparison_eligible']:
                    row.update(pred_x=float(int(raw_idx[j])%512),pred_y=float(int(raw_idx[j])//512),confidence=float(raw_conf[j]))
                    rows.append(row)
            processed+=len(indexes)
            (out/'progress.json').write_text(json.dumps(dict(stage='baseline_validation',model=name,tag=tag,processed=processed,total=len(sequences),elapsed_seconds=time.time()-began)))
    assert (len(rows),sum(r['status'] in POSITIVE for r in rows))==({'val':(4602,4305),'test':(4673,3999)}[split])
    selected=select_validation_threshold(rows) if split=='val' else score_rows(rows,threshold)
    metadata=dict(checkpoint=str(checkpoint),sha256=file_sha(checkpoint),frames=len(sequences),split=split,
        imgsz=512,batch=batch,players=False,model=name,preprocessing='cached OpenCV RGB INTER_LINEAR 512x288',
        annotation_sha256=json.loads((CACHE/'metadata.json').read_text())['annotation_sha256'])
    cache.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2))
    report=dict(model=name,tag=tag,selected=selected,at_05=score_rows(rows,.5),elapsed_seconds=time.time()-began,
                checkpoint=str(checkpoint),checkpoint_sha256=metadata['sha256'],validation_only=split=='val')
    (out/f'{tag}_{split}_metrics.json').write_text(json.dumps(report,indent=2))
    with (out/f'{tag}_{split}_raw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import shutil
    for path in out.glob(f'{tag}_{split}*'):shutil.copy2(path,own/path.name)
    print('BASELINE_VALIDATION_COMPLETE',json.dumps(report),flush=True)
    del model;torch.cuda.empty_cache()
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--all',action='store_true')
    parser.add_argument('--model',choices=['cnn','tracknet']);parser.add_argument('--checkpoint');parser.add_argument('--tag')
    parser.add_argument('--batch',type=int,default=8)
    args=parser.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    if args.all:
        source=Path('/content/drive/MyDrive/datasets/tennis_dataset')
        cases=[('cnn',source/'cnn_run_01/best.pt','cnn_original_e05'),
               ('cnn',source/'cnn_run_02_aug_ft05/epoch01_after_train.pt','cnn_prior_aug_e01'),
               ('tracknet',source/'tracknetv2_run_01/epoch04.pt','tracknet_original_e04')]
        reports=[evaluate(name,path,tag,args.batch) for name,path,tag in cases]
        print('BASELINE_SUMMARY',json.dumps([{k:r[k] for k in ['model','tag','selected']} for r in reports]),flush=True)
    else:evaluate(args.model,args.checkpoint,args.tag,args.batch)

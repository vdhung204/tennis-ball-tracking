"""Cache all ball candidates, preserving unscored frames for temporal context."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time
os.environ.setdefault('YOLO_CONFIG_DIR','/content/yolo_workspace/config')
import cv2
import numpy as np
from ultralytics import YOLO


def extract_candidates(result,previous_gray=None):
    image=result.orig_img
    height,width=image.shape[:2]
    small=cv2.resize(image,(512,288),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    delta=cv2.absdiff(gray,previous_gray) if previous_gray is not None else None
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    candidates=[]
    if result.boxes is not None:
        for box,confidence in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()):
            x1,y1,x2,y2=box
            x,y=(x1+x2)/2/width*512,(y1+y2)/2/height*288
            ix,iy=int(round(x)),int(round(y))
            ys,xs=slice(max(0,iy-2),min(288,iy+3)),slice(max(0,ix-2),min(512,ix+3))
            patch=hsv[ys,xs]
            yellow=float(np.mean((patch[:,:,0]>=18)&(patch[:,:,0]<=48)&(patch[:,:,1]>=40)&(patch[:,:,2]>=100))) if patch.size else 0.
            motion=float(delta[ys,xs].mean()/255) if delta is not None and delta[ys,xs].size else None
            candidates.append(dict(x=x,y=y,confidence=confidence,w=(x2-x1)/width*512,
                                   h=(y2-y1)/height*288,xyxy=box,motion=motion,yellow=yellow))
    return candidates,gray

def cache(checkpoint,split,destination,imgsz=1280,batch=16,players=False,rallies=None,gpu_memory_fraction=None):
    root=Path('/content/yolo_workspace')
    if gpu_memory_fraction is not None:
        import torch
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction,0)
        torch.set_num_threads(1)
    dataset=Path('/content/tennis_yolo')
    audit=json.loads((dataset/'audit.json').read_text())
    source=Path(audit['source_root'])
    with (dataset/'frame_manifest.csv').open(newline='') as file:
        frames=[r for r in csv.DictReader(file) if r['split']==split and (not rallies or r['rally'] in rallies)]
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(checkpoint))
    cv2.setNumThreads(1)
    previous={}
    began=time.time()
    with destination.with_suffix('.tmp').open('w') as output:
        for start in range(0,len(frames),batch):
            subset=frames[start:start+batch]
            results=model.predict([str(source/r['image_source']) for r in subset],imgsz=imgsz,
                                  batch=batch,conf=.1 if players else .001,iou=.7,max_det=30 if players else 20,
                                  classes=[0] if players else None,device=0,quantize=16,verbose=False)
            for record,result in zip(subset,results):
                width,height=int(record['width']),int(record['height'])
                assert result.orig_shape==(height,width)
                key=(record['video'],record['rally'])
                prior=previous.get(key)
                prior_gray=prior[1] if prior is not None and prior[0]+1==int(record['frame_id']) else None
                candidates,gray=extract_candidates(result,prior_gray)
                previous[key]=(int(record['frame_id']),gray)
                positive=record['status'] in ['visible','blurred_visible']
                row={k:record[k] for k in ['split','video','rally','image_source','status']}
                row.update(frame_id=int(record['frame_id']),width=width,height=height,
                           comparison_eligible=record['comparison_eligible']=='True',
                           gt_x=float(record['center_x'])/width*512 if positive else None,
                           gt_y=float(record['center_y'])/height*288 if positive else None,candidates=candidates)
                output.write(json.dumps(row)+'\n')
            progress=dict(stage='caching_player_candidates' if players else 'caching_ball_candidates',
                          processed=min(start+batch,len(frames)),total=len(frames),split=split,
                          elapsed_seconds=time.time()-began)
            (destination.parent/'cache_progress.json').write_text(json.dumps(progress))
            if start%(batch*50)==0:print(json.dumps(progress),flush=True)
    destination.with_suffix('.tmp').replace(destination)
    metadata=dict(checkpoint=str(checkpoint),sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                  frames=len(frames),split=split,imgsz=imgsz,batch=batch,players=players,
                  annotation_sha256=audit['annotation_sha256'])
    destination.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2))
    print('CACHE COMPLETE',json.dumps(metadata),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--split',choices=['val','test'],required=True)
    parser.add_argument('--destination',required=True)
    parser.add_argument('--imgsz',type=int,default=1280)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--players',action='store_true')
    parser.add_argument('--rallies',nargs='*')
    parser.add_argument('--gpu-memory-fraction',type=float)
    cache(**vars(parser.parse_args()))

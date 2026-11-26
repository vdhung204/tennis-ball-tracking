"""Bounded parallel decoding with the exact official PIL preprocessing path."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,gc,hashlib,json,sys,time
import cv2,numpy as np,torch
from ultralytics import YOLO
from ultralytics.data.loaders import autocast_list,LoadPilAndNumpy
sys.path.insert(0,'/content/yolo_workspace')
from cache_yolo_candidates import extract_candidates

def cache(checkpoint,split,destination,imgsz=1280,batch=16):
    dataset=Path('/content/tennis_yolo');audit=json.loads((dataset/'audit.json').read_text())
    source=Path(audit['source_root'])
    with (dataset/'frame_manifest.csv').open(newline='') as f:frames=[r for r in csv.DictReader(f) if r['split']==split]
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(checkpoint));cv2.setNumThreads(1);torch.set_num_threads(2)
    def decode(record):
        image=autocast_list([str(source/record['image_source'])])[0]
        try:return LoadPilAndNumpy._single_check(image).copy()
        finally:image.close()
    kwargs=dict(imgsz=imgsz,batch=batch,conf=.001,iou=.7,max_det=20,device=0,quantize=16,verbose=False)
    began=time.time();previous={};equivalent=True
    with ThreadPoolExecutor(max_workers=2) as pool,destination.with_suffix('.tmp').open('w') as output:
        futures=[pool.submit(decode,r) for r in frames[:batch]]
        for start in range(0,len(frames),batch):
            subset=frames[start:start+batch];images=[f.result() for f in futures]
            futures=[pool.submit(decode,r) for r in frames[start+batch:start+2*batch]]
            paths=[str(source/r['image_source']) for r in subset]
            if start==0:
                reference=model.predict(paths,**kwargs)
                fast=model.predict(images,**kwargs)
                equivalent=all(np.array_equal(a.orig_img,b.orig_img) and torch.equal(a.boxes.data,b.boxes.data)
                               for a,b in zip(reference,fast))
                results=reference
                print('PARALLEL_DECODE_EQUIVALENCE',equivalent,'checked',len(subset),'frames',flush=True)
                del reference,fast
            else:results=model.predict(images if equivalent else paths,**kwargs)
            assert len(results)==len(subset)
            for record,result in zip(subset,results):
                width,height=int(record['width']),int(record['height'])
                assert result.orig_shape==(height,width)
                key=(record['video'],record['rally']);prior=previous.get(key)
                old=prior[1] if prior is not None and prior[0]+1==int(record['frame_id']) else None
                candidates,gray=extract_candidates(result,old)
                previous[key]=(int(record['frame_id']),gray)
                positive=record['status'] in {'visible','blurred_visible'}
                row={k:record[k] for k in ['split','video','rally','image_source','status']}
                row.update(frame_id=int(record['frame_id']),width=width,height=height,
                    comparison_eligible=record['comparison_eligible']=='True',
                    gt_x=float(record['center_x'])/width*512 if positive else None,
                    gt_y=float(record['center_y'])/height*288 if positive else None,candidates=candidates)
                output.write(json.dumps(row)+'\n')
            if start%(batch*50)==0:
                print('CANDIDATE_CACHE',split,min(start+batch,len(frames)),'/',len(frames),
                      'seconds',round(time.time()-began,1),flush=True)
    destination.with_suffix('.tmp').replace(destination)
    with Path(checkpoint).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    metadata=dict(checkpoint=str(checkpoint),sha256=digest,frames=len(frames),split=split,imgsz=imgsz,
        batch=batch,players=False,annotation_sha256=audit['annotation_sha256'],
        decoder='official PIL path in two workers; canonical fallback if equivalence fails',
        parallel_decode_equivalence=equivalent,checked_frames=min(batch,len(frames)))
    destination.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2))
    print('CACHE_COMPLETE',json.dumps(metadata),flush=True)
    del model,results
    gc.collect();torch.cuda.empty_cache()

from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

CACHE=Path('/content/heatmap_cache_v2')
W,H=512,288
POSITIVE={'visible','blurred_visible'}

def load_records():
    metadata=json.loads((CACHE/'metadata.json').read_text())
    assert metadata['complete'] and metadata['pixel_equivalence_exact']
    with (CACHE/'frame_manifest.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    for i,row in enumerate(rows):
        row['index']=i;row['frame_id']=int(row['frame_id'])
        row['width']=int(row['width']);row['height']=int(row['height'])
        row['comparison_eligible']=row['comparison_eligible']=='True'
        positive=row['status'] in POSITIVE
        row['gt_x']=float(row['center_x'])/row['width']*W if positive else None
        row['gt_y']=float(row['center_y'])/row['height']*H if positive else None
    return rows

def make_sequences(records,split,training=False):
    groups=defaultdict(list)
    for row in records:
        if row['split']==split:groups[(row['video'],row['rally'])].append(row)
    sequences=[]
    for key,rows in sorted(groups.items()):
        segment=[]
        for row in sorted(rows,key=lambda r:r['frame_id']):
            if segment and row['frame_id']!=segment[-1]['frame_id']+1:segment=[]
            segment.append(row)
            triple=[segment[max(0,len(segment)-3+j)] for j in range(3)] if len(segment)>=3 else [segment[0]]*(3-len(segment))+segment
            if training:
                if len(segment)<3 or any(r['status']=='uncertain' for r in triple):continue
            sequences.append(triple)
    if training:assert len(sequences)=={'train':18400,'val':4319}[split],(split,len(sequences))
    return sequences

class CachedSequences(Dataset):
    def __init__(self,sequences,targets=False,augment=False):
        self.sequences=sequences;self.targets=targets;self.augment=augment
        self.images=np.load(CACHE/'rgb_uint8.npy',mmap_mode='r')
        self.yy,self.xx=np.ogrid[:H,:W]
    def __len__(self):return len(self.sequences)
    def __getitem__(self,index):
        rows=self.sequences[index]
        image=np.array(self.images[[r['index'] for r in rows]],copy=True).reshape(9,H,W)
        target=np.zeros((3,H,W),np.float32)
        if self.targets:
            for k,row in enumerate(rows):
                if row['status'] in POSITIVE:
                    target[k]=((self.xx-row['gt_x'])**2+(self.yy-row['gt_y'])**2<=2.5**2)
        # Spatial and photometric transforms are synchronized across all three frames.
        if self.augment:
            flipped=np.random.random()<.5
            if flipped:
                image=image[:,:,::-1].copy();target=target[:,:,::-1].copy()
            values=image.astype(np.float32)/255.
            contrast=np.random.uniform(.85,1.15);brightness=np.random.uniform(.85,1.15)
            values=np.clip(((values-.5)*contrast+.5)*brightness,0,1)
            self.last_augmentation=dict(flipped=bool(flipped),contrast=float(contrast),brightness=float(brightness),motion_blur=False)
            if np.random.random()<.15:
                direction=np.random.randint(4)
                kernel=np.zeros((3,3),np.float32)
                if direction==0:kernel[1,:]=1/3
                elif direction==1:kernel[:,1]=1/3
                elif direction==2:np.fill_diagonal(kernel,1/3)
                else:kernel=np.fliplr(np.eye(3,dtype=np.float32))/3
                values=cv2.filter2D(np.ascontiguousarray(values.transpose(1,2,0)),-1,kernel).transpose(2,0,1)
                self.last_augmentation.update(motion_blur=True,direction=int(direction),kernel=3)
        else:values=image.astype(np.float32)/255.
        x=torch.from_numpy(np.ascontiguousarray(values))
        return (x,torch.from_numpy(target),index) if self.targets else (x,index)

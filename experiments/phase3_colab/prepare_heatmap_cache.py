"""Cache deterministic OpenCV RGB resize; no augmentation or learned transform."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,json,os,shutil,time
import cv2
import numpy as np
from tqdm import tqdm

root=Path('/content/yolo_workspace')
data=Path('/content/tennis_yolo')
cache=Path('/content/heatmap_cache_v2');cache.mkdir(exist_ok=True)
own=Path(os.environ.get('TENNIS_RUN_DIR','/content/drive/MyDrive/tennis_cv_experiments_v2'))
p=argparse.ArgumentParser();p.add_argument('--splits',nargs='+',choices=['train','val','test'],default=['train','val','test'])
args=p.parse_args()
audit=json.loads((data/'audit.json').read_text())
source=Path(audit['source_root'])
with (data/'frame_manifest.csv').open(newline='') as f:
    reader=csv.DictReader(f);fieldnames=reader.fieldnames
    rows=[r for r in reader if r['split'] in args.splits]
shape=(len(rows),3,288,512)
meta_path=cache/'metadata.json'
target=cache/'rgb_uint8.npy'
cv2.setNumThreads(1)

def original_image(row):
    image=cv2.imread(str(source/row['image_source']))
    if image is None:raise FileNotFoundError(row['image_source'])
    assert image.shape[:2]==(int(row['height']),int(row['width']))
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    image=cv2.resize(image,(512,288),interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image.transpose(2,0,1))

metadata=json.loads(meta_path.read_text()) if meta_path.exists() else {}
valid=(metadata.get('complete') is True and (cache/'frame_manifest.csv').is_file() and metadata.get('annotation_sha256')==audit['annotation_sha256']
       and metadata.get('shape')==list(shape) and target.is_file())
began=time.time()
if not valid:
    required=int(np.prod(shape))
    assert shutil.disk_usage('/content').free>required+4*2**30, 'Insufficient space for derived image cache'
    output=np.lib.format.open_memmap(target,mode='w+',dtype=np.uint8,shape=shape)
    with ThreadPoolExecutor(max_workers=2) as pool,tqdm(total=len(rows),desc='Cache RGB 512x288',mininterval=10) as bar:
        # Bounded batches avoid retaining thousands of decoded frames on failure.
        for start in range(0,len(rows),64):
            for offset,image in enumerate(pool.map(original_image,rows[start:start+64])):
                output[start+offset]=image
                bar.update(1)
            processed=min(start+64,len(rows))
            (cache/'progress.json').write_text(json.dumps(dict(processed=processed,total=len(rows),elapsed_seconds=time.time()-began)))
    output.flush();del output
    metadata=dict(complete=True,shape=list(shape),dtype='uint8',annotation_sha256=audit['annotation_sha256'],
        preprocessing='OpenCV BGR->RGB, INTER_LINEAR resize to 512x288, uint8 before float()/255',
        source_root=str(source),opencv=cv2.__version__,cache_bytes=target.stat().st_size,
        elapsed_seconds=time.time()-began,derived_cache_can_be_regenerated=True,splits=args.splits)
    meta_path.write_text(json.dumps(metadata,indent=2))
    with (cache/'frame_manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
images=np.load(target,mmap_mode='r')
indices=np.linspace(0,len(rows)-1,16,dtype=int)
for index in indices:assert np.array_equal(images[index],original_image(rows[index])),rows[index]['image_source']
metadata['pixel_equivalence_checked_frames']=list(map(int,indices))
metadata['pixel_equivalence_exact']=True
meta_path.write_text(json.dumps(metadata,indent=2))
(own/'preflight').mkdir(exist_ok=True)
shutil.copy2(meta_path,own/'preflight/heatmap_cache_metadata.json')
print('EXACT_PIXEL_CACHE_VERIFIED',json.dumps(metadata),flush=True)

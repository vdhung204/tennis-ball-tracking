from pathlib import Path
import json
import cv2,numpy as np
from PIL import Image,ImageDraw
from heatmap_data import load_records,make_sequences,CachedSequences

sequences=make_sequences(load_records(),'train',training=True)
normal=CachedSequences(sequences,targets=True)
augmented=CachedSequences(sequences,targets=True,augment=True)
choices=[]
for status in ['visible','blurred_visible','fully_occluded','out_of_frame']:
    candidates=[i for i,s in enumerate(sequences) if s[-1]['status']==status]
    if candidates:choices.append((status,candidates[len(candidates)//2]))
sheet=Image.new('RGB',(1024,len(choices)*380),'white');draw=ImageDraw.Draw(sheet)
proof=[]
for row,(status,index) in enumerate(choices):
    np.random.seed(44+row)
    x0,y0,_=normal[index];x1,y1,_=augmented[index]
    config=augmented.last_augmentation
    for col,(x,y,label) in enumerate([(x0,y0,'ORIGINAL TRAIN'),(x1,y1,'AUGMENTED TRAIN')]):
        image=np.uint8(np.clip(x[-3:].numpy().transpose(1,2,0)*255,0,255)).copy()
        positions=np.argwhere(y[-1].numpy()>0)
        if len(positions):
            cy,cx=positions.mean(0)
            cv2.circle(image,(round(float(cx)),round(float(cy))),7,(0,255,0),1,cv2.LINE_AA)
        sheet.paste(Image.fromarray(image),(col*512,row*380+30))
        draw.text((col*512+8,row*380+8),f'{label} | {status}',fill='black')
    draw.text((8,row*380+325),'Green circle = TRAIN ground truth; no model prediction shown.',fill='black')
    draw.text((8,row*380+345),json.dumps(config),fill='black')
    proof.append(dict(status=status,source=sequences[index][-1]['image_source'],augmentation=config))
out=Path('/content/drive/MyDrive/tennis_cv_experiments_v2/preflight')
out.mkdir(exist_ok=True)
sheet.save(out/'augmentation_preview.jpg',quality=94)
(out/'augmentation_preview.json').write_text(json.dumps(proof,indent=2))
print('AUGMENTATION_PREVIEW',out/'augmentation_preview.jpg',json.dumps(proof),flush=True)

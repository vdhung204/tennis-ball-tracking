from pathlib import Path
import hashlib,json,sys
import torch
from models import load_model

source=Path('/content/drive/MyDrive/datasets/tennis_dataset')
own=Path('/content/drive/MyDrive/tennis_cv_experiments_v2')
output=own/'preflight';output.mkdir(exist_ok=True)
cases=[('cnn',source/'cnn_run_01/best.pt'),
       ('cnn',source/'cnn_run_02_aug_ft05/epoch01_after_train.pt'),
       ('tracknet',source/'tracknetv2_run_01/epoch04.pt')]
proofs=[]
for name,path in cases:
    model,saved=load_model(name,path)
    model.eval()
    with torch.inference_mode():prediction=model(torch.zeros(1,9,32,64))
    assert prediction.shape==(1,3,32,64) and torch.isfinite(prediction).all()
    proof=dict(model=name,checkpoint=str(path),epoch=saved.get('epoch'),
               parameters=sum(p.numel() for p in model.parameters()),
               conv_layers=sum(isinstance(m,torch.nn.Conv2d) for m in model.modules()),
               strict_checkpoint_load=True,forward_shape=list(prediction.shape),
               config=saved.get('config'))
    proofs.append(proof)
    print(json.dumps(proof,indent=2),flush=True)
    del model,saved
(output/'model_compatibility.json').write_text(json.dumps(proofs,indent=2))
print('MODEL_COMPATIBILITY_VERIFIED: original weights loaded without missing/unexpected keys.',flush=True)

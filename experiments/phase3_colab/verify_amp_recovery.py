"""Exercise finite, injected-overflow and recovered CUDA optimizer updates."""
import json
from pathlib import Path
import torch
from train_heatmaps import amp_optimizer_step

torch.manual_seed(42)
model=torch.nn.Linear(4,1).cuda()
optimizer=torch.optim.Adam(model.parameters(),lr=.01)
scaler=torch.amp.GradScaler('cuda',init_scale=128.)
x=torch.ones(2,4,device='cuda')
def update():
    optimizer.zero_grad(set_to_none=True)
    return amp_optimizer_step(model(x).square().mean(),model,optimizer,scaler)
assert update()[0]
before=[p.detach().clone() for p in model.parameters()]
steps=[s['step'].clone() for s in optimizer.state.values()]
scale=scaler.get_scale()
hook=model.weight.register_hook(lambda g:torch.full_like(g,float('inf')))
assert not update()[0]
hook.remove()
assert scaler.get_scale()==scale/2
assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))
assert all(torch.equal(a,s['step']) for a,s in zip(steps,optimizer.state.values()))
assert update()[0]
assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))
saved=torch.load('/content/phase2_runs/cnn_balanced_probe_v2/weights/last.pt',map_location='cpu',weights_only=False)
assert saved['epoch']==2 and not saved.get('validation_pending')
assert all(torch.isfinite(t).all() for t in saved['model_state_dict'].values())
report=dict(finite_step=True,overflow_skips_weight_and_momentum_update=True,
            scale_halved=True,next_finite_step_recovers=True,resumable_epoch=saved['epoch'],
            best_f1=saved['best_f1'],history=saved['history'])
out=Path('/content/drive/MyDrive/tennis_cv_experiments_v2/preflight/amp_recovery_check.json')
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

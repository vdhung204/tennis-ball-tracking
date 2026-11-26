"""Assemble and verify transferred model files; no GPU execution."""
from pathlib import Path
import hashlib,json,shutil,zipfile

root=Path('/content');index=json.loads((root/'phase2_selected_models_parts.json').read_text())
target=root/index['archive'];digest=hashlib.sha256()
with target.open('wb') as output:
    for item in index['parts']:
        data=(root/item['name']).read_bytes()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
        output.write(data);digest.update(data)
assert digest.hexdigest()==index['sha256']
with zipfile.ZipFile(target) as archive:
    assert all((root/name).resolve().is_relative_to(root) for name in archive.namelist())
    archive.extractall(root)
manifest=json.loads((root/'phase2_selected_models_manifest.json').read_text())
for item in manifest:
    path=root/item['path']
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']
    assert path.stat().st_size==item['bytes']
own=root/'drive/MyDrive/tennis_cv_experiments_v3/recovery'
shutil.copy2(target,own/target.name)
(own/'phase2_selected_models_transfer.json').write_text(json.dumps(index,indent=2))
print('HEATMAP_MODELS_RESTORED_AND_BACKED_UP',json.dumps(manifest),flush=True)

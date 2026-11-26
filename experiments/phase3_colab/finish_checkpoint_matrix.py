"""Verify and persist transferred native epochs; do not execute models."""
from pathlib import Path
import hashlib,json,shutil,zipfile

root=Path('/content');index=json.loads((root/'phase2_full_checkpoint_matrix_parts.json').read_text())
target=root/index['archive'];digest=hashlib.sha256()
with target.open('wb') as output:
    for item in index['parts']:
        data=(root/item['name']).read_bytes()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
        output.write(data);digest.update(data)
assert digest.hexdigest()==index['sha256']
with zipfile.ZipFile(target) as z:
    assert all((root/name).resolve().is_relative_to(root) for name in z.namelist())
    z.extractall(root)
manifest=json.loads((root/'phase2_full_checkpoint_matrix_manifest.json').read_text())
for item in manifest:
    with (root/item['path']).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==item['sha256']
own=root/'drive/MyDrive/tennis_cv_experiments_v3/recovery'
temporary=own/(target.name+'.tmp');shutil.copy2(target,temporary);temporary.replace(own/target.name)
(root/'phase2_control/full_checkpoint_matrix_ready.json').write_text(json.dumps(dict(sha256=digest.hexdigest(),files=manifest),indent=2))
print('FULL_CHECKPOINT_MATRIX_VERIFIED_AND_PERSISTED',len(manifest),flush=True)

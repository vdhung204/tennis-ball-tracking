"""Refresh delivery documentation and include completed visual QA; no inference."""
from pathlib import Path
import hashlib,json,shutil,zipfile
from phase3_evaluation import OWN,sha,status,write

package=Path('/content/TennisCV_Phase3')
qa=json.loads(Path('/content/phase2_control/visual_qa.json').read_text())
assert qa['stage']=='visual_qa_complete' and qa['rendering_spot_checks_passed']
summary=json.loads((package/'summary.json').read_text())
proof=json.loads((package/'verification.json').read_text())
assert proof['export']['all_state_tensors_equal']
assert not proof['real_video']['annotations_used_for_inference']
status('finalizing_verified_delivery')
p=package/'baseline_visualizer/README_TENNIS.txt'
p.write_text(p.read_text().replace('MyDrive/datasets/tennis_dataset/yolo_run_01/tennis_visualizer',
    'MyDrive/tennis_cv_experiments_v3/delivery/TennisCV_Phase3/baseline_visualizer'))
for name in ['finalize_phase3.py','repack_phase3_delivery.py']:
    shutil.copy2(Path('/content/phase2_tools')/name,package/'code'/name)
write(package/'visual_qa.json',qa)
manifest=[]
for p in sorted(package.rglob('*')):
    if p.is_file() and p!=package/'manifest.json':
        manifest.append(dict(path=str(p.relative_to(package)),bytes=p.stat().st_size,sha256=sha(p)))
write(package/'manifest.json',manifest)
archive=Path('/content/TennisCV_Phase3.zip')
with zipfile.ZipFile(archive.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in package.rglob('*'):
        if p.is_file():z.write(p,str(Path(package.name)/p.relative_to(package)))
archive.with_suffix('.tmp').replace(archive)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
delivery=OWN/'delivery';delivery.mkdir(exist_ok=True)
shutil.copytree(package,delivery/package.name,dirs_exist_ok=True)
shutil.copy2(archive,delivery/archive.name)
assert sha(delivery/archive.name)==sha(archive)
parts=Path('/content/phase3_delivery_parts');parts.mkdir(exist_ok=True)
drive_parts=delivery/'parts';drive_parts.mkdir(exist_ok=True)
index=[]
with archive.open('rb') as stream:
    while chunk:=stream.read(32*2**20):
        name=f'TennisCV_Phase3.part{len(index)+1:03}'
        path=parts/name;path.write_bytes(chunk);shutil.copy2(path,drive_parts/name)
        index.append(dict(name=name,bytes=len(chunk),sha256=hashlib.sha256(chunk).hexdigest()))
part_manifest=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),parts=index)
write(parts/'manifest.json',part_manifest);write(drive_parts/'manifest.json',part_manifest)
ready=dict(stage='artifacts_ready',revision=2,archive=str(archive),drive_archive=str(delivery/archive.name),
    bytes=archive.stat().st_size,sha256=sha(archive),comparison=summary['comparison'],
    parts_manifest=str(parts/'manifest.json'),drive_parts_manifest=str(drive_parts/'manifest.json'),
    tensor_export_verified=True,real_video_input_verified=True,visual_qa_pending=False)
write(Path('/content/phase2_control/artifacts_ready.json'),ready);write(OWN/'artifacts_ready.json',ready)
status('artifacts_ready',revision=2)
print('VERIFIED_DELIVERY_REVISION_2',json.dumps(ready),flush=True)

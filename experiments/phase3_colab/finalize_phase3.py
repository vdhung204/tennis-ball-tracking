"""Build private deliverables, verify export tensors and exercise real MP4 input."""
from pathlib import Path
import hashlib,json,os,platform,shutil,subprocess,sys,time,zipfile
import cv2,numpy as np,ultralytics
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer
from phase3_evaluation import LOCAL,OWN,ROOT,sha,status,write

package=Path('/content/TennisCV_Phase3')
summary=json.loads((LOCAL/'summary.json').read_text());assert summary['stage']=='evaluation_complete'
frozen=summary['selection']
visualizer=package/'visualizer';visualizer.mkdir(parents=True,exist_ok=True)
status('building_delivery')
for source in (ROOT/'tennis_visualizer').glob('*.py'):shutil.copy2(source,visualizer/source.name)
for name in ['court_calibration.json','demo_input.mp4']:
    shutil.copy2(ROOT/'tennis_visualizer'/name,visualizer/name)
instructions=(ROOT/'tennis_visualizer/README_TENNIS.txt').read_text()
instructions=instructions.replace('MyDrive/datasets/tennis_dataset/yolo_run_01/tennis_visualizer',
    'MyDrive/tennis_cv_experiments_v3/delivery/TennisCV_Phase3/visualizer')
(visualizer/'README_TENNIS.txt').write_text(instructions)
weights=visualizer/'weights';weights.mkdir(exist_ok=True)
shutil.copy2(ROOT/'tennis_visualizer/weights/yolo11s.pt',weights/'yolo11s.pt')
winner=frozen['models']['yolo'];source=Path(winner['case']['checkpoint'])
deploy=weights/'ball_yolo11s.pt';shutil.copy2(source,deploy)
strip_optimizer(deploy)
original=YOLO(str(source)).model.float().state_dict()
exported=YOLO(str(deploy)).model.float().state_dict()
assert original.keys()==exported.keys()
assert all(torch.equal(original[key],exported[key]) for key in original),'Export changed model tensors'
proof=dict(source_checkpoint_sha256=sha(source),deploy_checkpoint_sha256=sha(deploy),
    all_state_tensors_equal=True,compared_tensors=len(original),selected_model=winner['case']['tag'],
    source_checkpoint=str(source),tracker_selection_split='val',test_used_for_selection=False,
    court_method='manual calibration for fixed cameras',offline_association=True,
    imgsz=1280,batch=16,quantize=16,source_checkpoint_bytes=source.stat().st_size,
    deployment_checkpoint_bytes=deploy.stat().st_size,
    runtime=dict(python=platform.python_version(),torch=torch.__version__,ultralytics=ultralytics.__version__,
                 numpy=np.__version__,opencv=cv2.__version__,gpu=torch.cuda.get_device_name(0)))
write(visualizer/'deployment_manifest.json',proof)
del original,exported
shutil.copy2(winner['selection'],visualizer/'tracker_selection.json')
reports=visualizer/'reports';reports.mkdir(exist_ok=True)
for split in ['val','test']:
    folder=LOCAL/('validation' if split=='val' else 'test')/winner['case']['tag']
    shutil.copy2(folder/f'{split}_tracking_metrics.json',reports/f'{split}_tracking_metrics.json')
for name in ['summary.json','comparison.json','comparison.csv','frozen_selection.json']:
    shutil.copy2(LOCAL/name,package/name)
analysis=package/'reports';analysis.mkdir(exist_ok=True)
for folder in ['validation','test']:
    shutil.copytree(LOCAL/folder,analysis/folder,dirs_exist_ok=True)
shutil.copy2(LOCAL/'registry.json',analysis/'registry.json')
metadata_folder=analysis/'cache_metadata';metadata_folder.mkdir(exist_ok=True)
for metadata in (LOCAL/'caches').glob('*.metadata.json'):shutil.copy2(metadata,metadata_folder/metadata.name)
models=package/'models';models.mkdir(exist_ok=True)
for model in ['cnn','tracknet']:
    case=frozen['models'][model]['case']
    shutil.copy2(case['checkpoint'],models/f'{model}_selected.pt')
write(models/'selected_models.json',{model:choice['case'] for model,choice in frozen['models'].items()})
code=package/'code';code.mkdir(exist_ok=True)
for p in Path('/content/phase2_tools').glob('*.py'):shutil.copy2(p,code/p.name)
shutil.copy2(ROOT/'pipeline_definitions.py',code/'pipeline_definitions.py')
for name in ['yolo_point_metrics.py','evaluate_yolo_points.py','cache_yolo_candidates.py',
             'evaluate_temporal_candidates.py','temporal_ball_tracker.py']:
    shutil.copy2(ROOT/name,code/name)
shutil.copytree(LOCAL/'previews',package/'previews',dirs_exist_ok=True)
history=package/'training_history';history.mkdir(exist_ok=True)
for run in ['cnn_balanced_probe_v2','tracknet_balanced_probe_v2','yolo_blur_scale_v2']:
    for name in ['history.json','status.json','config.json']:
        p=Path('/content/phase2_runs')/run/name
        if p.exists():shutil.copy2(p,history/f'{run}_{name}')
    if run!='yolo_blur_scale_v2' and not (history/f'{run}_config.json').exists():
        native=torch.load(Path('/content/phase2_runs')/run/'weights/best.pt',map_location='cpu',weights_only=False)
        if 'config' in native:write(history/f'{run}_config.json',native['config'])
        del native
native_run=Path('/content/phase2_runs/ultralytics/yolo_blur_scale_v2')
if native_run.exists():
    shutil.copytree(native_run,OWN/'yolo_blur_scale_v2/ultralytics_run',dirs_exist_ok=True)
    for name in ['args.yaml','results.csv']:
        if (native_run/name).exists():shutil.copy2(native_run/name,history/f'yolo_native_{name}')
completed_logs=sorted((OWN/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)
if completed_logs:
    log_folder=history/'logs';log_folder.mkdir(exist_ok=True)
    # The newest log belongs to this still-running packaging job.
    for log in completed_logs[:-1]:shutil.copy2(log,log_folder/log.name)
if (OWN/'jobs').exists():shutil.copytree(OWN/'jobs',history/'jobs',dirs_exist_ok=True)
notebook=json.loads((ROOT/'tennis_visualizer/TennisVisualizer_Colab.ipynb').read_text())
for cell in notebook['cells']:
    source_text=''.join(cell['source']).replace('/content/drive/MyDrive/datasets/tennis_dataset/yolo_run_01/tennis_visualizer',
        '/content/drive/MyDrive/tennis_cv_experiments_v3/delivery/TennisCV_Phase3/visualizer')
    cell['source']=source_text.splitlines(keepends=True)
    if cell['cell_type']=='code':cell['outputs']=[];cell['execution_count']=None
(visualizer/'TennisVisualizer_Colab.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1))

# Preserve the previous runnable release alongside the frozen experiment.
# The experimental checkpoint/configuration and its measured results stay unchanged.
baseline=package/'baseline_visualizer';baseline.mkdir(exist_ok=True)
for p in (ROOT/'tennis_visualizer').iterdir():
    if p.is_file() and (p.suffix in {'.py','.ipynb'} or p.name in
                       {'court_calibration.json','demo_input.mp4','deployment_manifest.json','tracker_selection.json','README_TENNIS.txt'}):
        shutil.copy2(p,baseline/p.name)
shutil.copytree(ROOT/'tennis_visualizer/weights',baseline/'weights',dirs_exist_ok=True)
shutil.copytree(ROOT/'tennis_visualizer/reports',baseline/'reports',dirs_exist_ok=True)
old_path='MyDrive/datasets/tennis_dataset/yolo_run_01/tennis_visualizer'
new_path='MyDrive/tennis_cv_experiments_v3/delivery/TennisCV_Phase3/baseline_visualizer'
for name in ['TennisVisualizer_Colab.ipynb','README_TENNIS.txt']:
    p=baseline/name;p.write_text(p.read_text().replace(old_path,new_path))
baseline_manifest=json.loads((baseline/'deployment_manifest.json').read_text())
assert sha(baseline/'weights/ball_yolo11s.pt')==baseline_manifest['deploy_checkpoint_sha256']
assert baseline_manifest['source_checkpoint_sha256']==frozen['models']['yolo']['baseline']['sha256']

status('testing_real_video_input')
subprocess.run([sys.executable,'-u',str(visualizer/'run_tennis_visualizer.py'),
    '--video',str(visualizer/'demo_input.mp4'),'--camera','video_001',
    '--output',str(visualizer/'end_to_end_demo.mp4')],cwd=visualizer,check=True)
integration=json.loads((visualizer/'end_to_end_demo.json').read_text())
assert integration['frames']==177 and not integration['annotations_used_for_inference']
assert integration['source_fps']==integration['output_fps']==30.
write(package/'verification.json',dict(export=proof,real_video=integration))

lines=['# Tennis CV — kết quả so sánh CNN, TrackNetV2 và YOLO','',
    'Checkpoint và tham số tracking được chọn trên validation trước khi chấm test.',
    'Các mô hình CNN/TrackNet nhận 3 frame ở 512×288; YOLO nhận 1 frame ở 1280.',
    'Tracking chạy offline và dùng ngữ cảnh tương lai. Tâm sai quá 5 pixel tính FP + FN.','',
    '| Mô hình | Val tracking F1 (%) | Test tracking F1 (%) | Test recall (%) |',
    '|---|---:|---:|---:|']
for row in summary['comparison']:
    if row['role']=='case':lines.append(f"| {row['model']} ({row['case']}) | {100*row['validation_tracked_f1']:.2f} | {100*row['test_tracked_f1']:.2f} | {100*row['test_recall']:.2f} |")
lines+=['','`comparison.csv` chứa cả baseline và bản được chọn; `previews/` có ba video cùng rally test.',
    '`visualizer/` là bản thử nghiệm chọn trên validation; `baseline_visualizer/` giữ nguyên trọng số và cấu hình bản phát hành trước.',
    'Fine-tune CNN và YOLO giảm F1 test so với baseline trong lần chạy này. Bản thử nghiệm không thay thế bản đang dùng.',
    '`models/` chứa checkpoint native CNN/TrackNet được chọn; `training_history/` và `code/` giữ lịch sử và code.',
    'Checkpoint fine-tune gốc và mọi epoch YOLO vẫn nằm trong thư mục thí nghiệm trên Drive.','',
    '## Chạy video bằng YOLO','',
    'Để dùng bản trước, mở notebook trong `baseline_visualizer/`. Notebook trong `visualizer/` chạy checkpoint thử nghiệm.','',
    'Mở `visualizer/TennisVisualizer_Colab.ipynb` hoặc chạy trong thư mục `visualizer/`:',
    '```text','python run_tennis_visualizer.py --video input.mp4 --camera video_001 --output result.mp4','```','',
    'Yêu cầu ultralytics==8.4.218, PyTorch CUDA và FFmpeg. Video đầu vào không cần annotation.',
    'Hiệu chỉnh sân thủ công hỗ trợ hai góc máy cố định video_001/video_005; góc máy mới cần hiệu chỉnh riêng.',
    'Hai VĐV dùng YOLO11s COCO person. Chấm bóng trên sân nhỏ là phép chiếu 2D, không phải vị trí 3D hay điểm rơi.',
    'Video preview từ dataset phát ở 30 fps; video đầu vào MP4 giữ FPS nguồn.',
    'Tăng validation F1 không bảo đảm tăng F1 trên video mới. Test được báo cáo nguyên trạng, không dùng để chọn lại mô hình.']
(package/'README.md').write_text('\n'.join(lines)+'\n')
from render_phase3_plots import render as render_plots
render_plots(package)
manifest=[]
for p in sorted(package.rglob('*')):
    if p.is_file():manifest.append(dict(path=str(p.relative_to(package)),bytes=p.stat().st_size,sha256=sha(p)))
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
ready=dict(stage='artifacts_ready',archive=str(archive),drive_archive=str(delivery/archive.name),
    bytes=archive.stat().st_size,sha256=sha(archive),comparison=summary['comparison'],
    parts_manifest=str(parts/'manifest.json'),drive_parts_manifest=str(drive_parts/'manifest.json'),
    tensor_export_verified=True,real_video_input_verified=True,visual_qa_pending=True)
write(Path('/content/phase2_control/artifacts_ready.json'),ready)
write(OWN/'artifacts_ready.json',ready)
status('artifacts_ready')
print('ARTIFACTS_READY',json.dumps(ready),flush=True)

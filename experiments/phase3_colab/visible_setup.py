from IPython.display import display, Markdown

display(Markdown('# Tennis CV — tiếp tục YOLO trên tài khoản mới\n\nNotebook chuẩn bị phiên và kiểm tra dữ liệu/checkpoint. Mỗi bước có cell và output\nhiển thị trực tiếp. Các lệnh dùng tiến trình con đều chờ hoàn tất và chuyển log về\ncell, không tạo job train tách rời.\n\nBản đối chứng đã đóng băng: YOLO + association val F1 **94,27%**, test F1 **80,57%**.\nGiai đoạn mới chọn cấu hình trên validation. Cell cuối nhận các thử nghiệm agent\nđã chuẩn bị, in cấu hình/lệnh và chạy trực tiếp với log trong notebook.\n\nNếu T4 còn chờ cấp tài nguyên, giữ notebook này để chạy sau khi Colab kết nối.\n\nCNN và TrackNet đã hoàn tất; phiên này tiếp tục YOLO. Validation F1 raw: CNN 89,42%; TrackNet 80,33%. Chưa phải kết quả test.\n'))

display(Markdown('## 1. Kiểm tra runtime và kết nối Drive'))

from pathlib import Path
import sys, os, json, hashlib, shutil, zipfile, subprocess
import torch
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Chưa có GPU')
from google.colab import drive
drive.mount('/content/drive')
MYDRIVE=Path('/content/drive/MyDrive')
assert MYDRIVE.is_dir()
OWN_RUN=MYDRIVE/'tennis_cv_experiments_v3'
OWN_RUN.mkdir(exist_ok=True)
print('Kết quả thử nghiệm mới lưu riêng tại:', OWN_RUN)

display(Markdown('## 2. Tìm nguồn dữ liệu và bản sao phiên trước'))

# Có thể sửa hai biến này thành đường dẫn cụ thể nếu cần.
SOURCE_ZIP=None
STATE_ZIP=None

folders=[p for p in MYDRIVE.iterdir() if p.is_dir() and p.name.lower().startswith('datasets')]
if SOURCE_ZIP is None:
    candidates=[p/'tennis_dataset/tennis_dataset.zip' for p in folders]
    candidates=[p for p in candidates if p.is_file()]
    assert len(candidates)==1, f'Cần xác định SOURCE_ZIP từ các đường dẫn: {candidates}'
    SOURCE_ZIP=candidates[0]
else: SOURCE_ZIP=Path(SOURCE_ZIP)

if STATE_ZIP is None:
    candidates=[Path('/content/YOLO_final_run_state.zip'),OWN_RUN/'YOLO_final_run_state.zip']
    candidates += [p/'tennis_dataset/yolo_run_01/YOLO_final_run_state.zip' for p in folders]
    candidates=[p for p in candidates if p.is_file()]
    assert candidates, 'Bản sao phiên chưa chuyển tới runtime/Drive. Agent cần chuyển YOLO_final_run_state.zip trước bước 3.'
    STATE_ZIP=candidates[0]
else: STATE_ZIP=Path(STATE_ZIP)
print('Dataset:',SOURCE_ZIP,'| GiB:',round(SOURCE_ZIP.stat().st_size/2**30,2))
print('Bản sao phiên:',STATE_ZIP)
print('Lịch sử CNN/TrackNet:',SOURCE_ZIP.parent)
assert SOURCE_ZIP.is_file() and STATE_ZIP.is_file()

display(Markdown('## 3. Xác minh và khôi phục workspace'))

ROOT=Path('/content/yolo_workspace')
EXPECTED_STATE_SHA='533e884a44b1df50494fa0bb5496fbac39b2e8089dff1b4090ee6b65fe18f0a8'
with STATE_ZIP.open('rb') as stream:
    digest=hashlib.file_digest(stream,'sha256').hexdigest()
assert digest==EXPECTED_STATE_SHA, 'Sai checksum gói sao lưu'
marker=Path('/content/.phase2_restored_state_sha')
if marker.exists() and marker.read_text()==digest:
    print('Workspace đã khôi phục từ đúng bản sao; giữ nguyên các file hiện tại.')
else:
    assert not ROOT.exists(), 'Workspace đã có dữ liệu. Cần agent kiểm tra trước khi khôi phục, không ghi đè.'
    with zipfile.ZipFile(STATE_ZIP) as archive:
        for member in archive.infolist():
            target=(Path('/content')/member.filename).resolve()
            assert target.is_relative_to(Path('/content')), 'Unsafe archive path'
        archive.extractall('/content')
    marker.write_text(digest)
print('Đã khôi phục:',ROOT)
baseline=json.loads((ROOT/'tennis_visualizer/reports/final_summary.json').read_text())
print('Baseline test F1:',round(100*baseline['test']['tracked']['f1'],2),'%')

display(Markdown('## 4. Cài thư viện và hiển thị log của mọi lệnh'))

def run_visible(command,cwd=None):
    import uuid, re, time
    log_dir=OWN_RUN/'logs'
    log_dir.mkdir(exist_ok=True)
    log_path=log_dir/(uuid.uuid4().hex+'.log')
    print('RUN:', ' '.join(map(str,command)),flush=True)
    print('Log lưu tại:',log_path,flush=True)
    process=subprocess.Popen(list(map(str,command)),cwd=cwd,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        last_progress=0.
        progress_line=re.compile(r'\d{1,3}%|\d+/\d+\s+[\d.]+G')
        with log_path.open('w') as log:
            for line in process.stdout:
                log.write(line);log.flush()
                is_progress=bool(progress_line.search(line))
                if not is_progress or time.monotonic()-last_progress>=10:
                    print(line,end='',flush=True)
                    if is_progress:last_progress=time.monotonic()
        code=process.wait()
        if code:raise subprocess.CalledProcessError(code,command)
        return str(log_path)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        raise

run_visible([sys.executable,'-m','pip','install','ultralytics==8.4.218'])
import ultralytics
print('Ultralytics:',ultralytics.__version__)

display(Markdown('## 5. Giải nén dữ liệu và tạo lại image links'))

from tqdm import tqdm
DATA_DEST=Path('/content/tennis_data')
DATA_DEST.mkdir(exist_ok=True)
ready=Path('/content/.phase2_dataset_ready')
EXPECTED_ANNOTATION_SHA='6458d9b767f1d0029d48a341db654dd8913b189ddea2f0aeccddd0530d9b2445'
if not (ready.exists() and ready.read_text()==EXPECTED_ANNOTATION_SHA):
    with zipfile.ZipFile(SOURCE_ZIP) as archive:
        entries=archive.infolist()
        required=sum(item.file_size for item in entries)
        assert shutil.disk_usage('/content').free>required+8*2**30, 'Thiếu dung lượng giải nén'
        for item in entries:
            assert (DATA_DEST/item.filename).resolve().is_relative_to(DATA_DEST.resolve())
            assert '\\' not in item.filename
        for item in tqdm(entries,desc='Giải nén dữ liệu',mininterval=10):
            archive.extract(item,DATA_DEST)
    sources=[p for p in [DATA_DEST,*DATA_DEST.iterdir()] if p.is_dir() and all((p/s).is_dir() for s in ['train','val','test'])]
    assert len(sources)==1,sources
    run_visible([sys.executable,str(ROOT/'prepare_yolo_dataset.py'),
                 '--source',str(sources[0]),'--destination','/content/tennis_yolo'],cwd=ROOT)
    audit=json.loads(Path('/content/tennis_yolo/audit.json').read_text())
    assert audit['annotation_sha256']==EXPECTED_ANNOTATION_SHA
    assert [audit['splits'][s]['yolo_images'] for s in ['train','val','test']]==[19938,4631,4702]
    ready.write_text(EXPECTED_ANNOTATION_SHA)
else:print('Dữ liệu đã được chuẩn bị và xác minh trong phiên này.')
audit=json.loads(Path('/content/tennis_yolo/audit.json').read_text())
for split,counts in audit['splits'].items():
    print(split,counts)

display(Markdown('## 6. Kiểm tra checkpoint và tìm code CNN/TrackNet gốc'))

selected=ROOT/'refine_low_lr_best_point_f1.pt'
checkpoint=torch.load(selected,map_location='cpu',weights_only=False)
assert hashlib.sha256(selected.read_bytes()).hexdigest()=='e2d3b90939e73cb514867666bd6468039638ff61d11ac0bd284128a3a4c590c8'
print('YOLO: epoch',int(checkpoint['epoch'])+1,'| có optimizer:',checkpoint.get('optimizer') is not None)
del checkpoint
records=[]
for run_name in ['cnn_run_01','cnn_run_02_aug_ft05','tracknetv2_run_01']:
    directory=SOURCE_ZIP.parent/run_name
    if directory.is_dir():
        for path in sorted(directory.glob('*.pt')):
            records.append({'run':run_name,'file':str(path),'MiB':round(path.stat().st_size/2**20,2)})
import pandas as pd
display(pd.DataFrame(records))
(OWN_RUN/'checkpoint_inventory.json').write_text(json.dumps(records,indent=2))
source_archive=SOURCE_ZIP.parent.parent/'tennis_ball_tracking.zip'
if source_archive.is_file():
    with zipfile.ZipFile(source_archive) as archive:
        names=[name for name in archive.namelist() if name.endswith(('.ipynb','.py')) and any(key in name.lower() for key in ['cnn','tracknet','train'])]
    print('Các file nguồn có trong bản ZIP project:')
    print('\n'.join(names[:60]))
else:print('Chưa tìm thấy ZIP project chứa code huấn luyện cũ; cần agent kiểm tra nguồn code trước khi train CNN/TrackNet.')

display(Markdown('## 7. Chạy các thử nghiệm trực tiếp trong notebook\n\nAgent chuẩn bị từng lệnh trong hàng đợi riêng của runtime. Cell dưới in tên bước,\ncấu hình và lệnh thực tế trước khi chạy. Toàn bộ stdout/stderr hiện ở đây; bấm\nStop sẽ dừng tiến trình đang chạy của cell. Mỗi bước còn có file log để kiểm tra.\nCell chờ bước tiếp theo tối đa 60 phút hoặc kết thúc khi agent báo hoàn tất.\n\nCNN/TrackNet cần kiểm tra implementation thực tế trước khi quyết định cách nạp\npretrained hoặc thay loss. Các checkpoint mới phải lưu đủ optimizer/scaler và\nlịch sử; kết quả test không dùng để chọn cấu hình. Mọi đầu ra mới lưu vào\n`MyDrive/tennis_cv_experiments_v3`, giữ nguyên lịch sử và baseline cũ.'))

os.environ['TENNIS_RUN_DIR']=str(OWN_RUN)
run_visible([sys.executable,'/content/phase2_tools/restore_yolo_progress.py'])

import time
from IPython.display import display, Markdown, Image, Video
CONTROL=Path('/content/phase2_control')
(CONTROL/'queue').mkdir(parents=True,exist_ok=True)
(CONTROL/'results').mkdir(exist_ok=True)
idle_since=time.monotonic()
last_heartbeat=0
while True:
    if (CONTROL/'STOP').exists():
        print('Agent đã hoàn tất lượt làm việc. Không còn lệnh nào được chạy.')
        break
    pending=[p for p in sorted((CONTROL/'queue').glob('*.json'))
             if not (CONTROL/'results'/p.name).exists()]
    if not pending:
        if time.monotonic()-idle_since>3600:
            print('Đã chờ agent 60 phút. Chạy lại cell này khi cần tiếp tục.')
            break
        if time.monotonic()-last_heartbeat>30:
            print('Đang chờ bước tiếp theo từ agent...',flush=True)
            last_heartbeat=time.monotonic()
        time.sleep(3)
        continue
    for request in pending:
        job=json.loads(request.read_text())
        display(Markdown('### '+job['title']))
        print('Cấu hình:',json.dumps(job.get('configuration',{}),ensure_ascii=False,indent=2))
        command=job['command']
        assert command[0] in [sys.executable,'python3','/usr/bin/python3']
        # New run code receives a private output base, outside the shared datasets.
        os.environ['TENNIS_RUN_DIR']=str(OWN_RUN)
        started=time.time()
        result={'title':job['title'],'started':started,'command':command}
        (CONTROL/'current_job.json').write_text(json.dumps(dict(result,stage='running'),indent=2))
        try:
            log_path=run_visible(command,cwd=job.get('cwd','/content'))
            result.update(stage='complete',seconds=time.time()-started,log_path=log_path)
            for artifact in job.get('artifacts',[]):
                path=Path(artifact['path'])
                if not path.exists():continue
                if artifact['kind']=='image':display(Image(filename=str(path)))
                elif artifact['kind']=='video':display(Video(str(path),embed=True))
                elif artifact['kind']=='csv':display(pd.read_csv(path).head(30))
                elif artifact['kind']=='json':print(path.read_text())
        except BaseException as error:
            result.update(stage='failed',error=f'{type(error).__name__}: {error}')
            (CONTROL/'results'/request.name).write_text(json.dumps(result,indent=2))
            raise
        (CONTROL/'results'/request.name).write_text(json.dumps(result,indent=2))
        (CONTROL/'current_job.json').write_text(json.dumps(result,indent=2))
        (OWN_RUN/'jobs').mkdir(exist_ok=True)
        (OWN_RUN/'jobs'/request.name).write_text(json.dumps(result,indent=2))
        idle_since=time.monotonic()
        print('HOÀN TẤT:',job['title'],'| giây:',round(result['seconds'],1),flush=True)

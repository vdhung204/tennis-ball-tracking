"""Restore durable run state and reconcile jobs inside the visible notebook."""
from pathlib import Path
import hashlib,json,os,shutil,time,zipfile

def restore():
    own=Path(os.environ.get('TENNIS_RUN_DIR','/content/drive/MyDrive/tennis_cv_experiments_v3'))
    local=Path('/content/phase2_runs');control=Path('/content/phase2_control')
    (control/'results').mkdir(parents=True,exist_ok=True)
    model_archive=own/'recovery/phase2_selected_models.zip'
    missing_models=any(not (local/run/'weights/best.pt').exists()
        for run in ['cnn_balanced_probe_v2','tracknet_balanced_probe_v2'])
    if missing_models and model_archive.exists():
        print('Khôi phục hai checkpoint CNN/TrackNet đã fine-tune.',flush=True)
        root=Path('/content')
        with zipfile.ZipFile(model_archive) as archive:
            assert all((root/name).resolve().is_relative_to(root) for name in archive.namelist())
            archive.extractall(root)
        manifest=json.loads((root/'phase2_selected_models_manifest.json').read_text())
        for item in manifest:
            with (root/item['path']).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']
    previous_evaluation=own/'phase3_evaluation'
    if previous_evaluation.exists():
        print('Khôi phục các kết quả đánh giá đã lưu từ phiên trước.',flush=True)
        for source in previous_evaluation.rglob('*'):
            if not source.is_file() or source.name.endswith('.tmp'):continue
            destination=Path('/content/phase3_evaluation')/source.relative_to(previous_evaluation)
            if destination.exists():continue
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    matrix_archive=own/'recovery/phase2_full_checkpoint_matrix.zip'
    matrix_ready=control/'full_checkpoint_matrix_ready.json'
    if matrix_archive.exists() and not matrix_ready.exists():
        print('Khôi phục các epoch CNN/TrackNet để chọn theo F1 tracking.',flush=True)
        root=Path('/content')
        with zipfile.ZipFile(matrix_archive) as archive:
            assert all((root/name).resolve().is_relative_to(root) for name in archive.namelist())
            archive.extractall(root)
        manifest=json.loads((root/'phase2_full_checkpoint_matrix_manifest.json').read_text())
        for item in manifest:
            with (root/item['path']).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']
        matrix_ready.write_text(json.dumps(dict(files=manifest),indent=2))
    for run,job_name in [('yolo_blur_scale_smoke','008_yolo_preflight.json'),('yolo_blur_scale_v2','009_yolo_probe.json')]:
        persistent=own/run;output=local/run
        if not (persistent/'status.json').exists():continue
        state=json.loads((persistent/'status.json').read_text())
        job_path=control/'queue'/job_name
        completed=state.get('stage')=='complete'
        if completed:
            result=dict(title=run,stage='complete',restored_completed_job=True,previous_status=state)
            (control/'results'/job_name).write_text(json.dumps(result,indent=2))
            print('Đã hoàn tất từ phiên trước, không chạy lại:',run,flush=True)
            if run.endswith('_smoke'):continue
        if run.endswith('_smoke'):
            # A smoke test has no production optimizer state worth resuming.
            # If unfinished, rerun the isolated preflight on the new VM.
            continue
        output.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','history.json','selected_validation.json']:
            source=persistent/name
            if source.is_file() and not (output/name).exists():(output/name).write_bytes(source.read_bytes())
        restored=[]
        for source in sorted((persistent/'weights').glob('*.pt')):
            target=output/'weights'/source.name;target.parent.mkdir(exist_ok=True)
            if target.exists() and target.stat().st_size==source.stat().st_size:continue
            print('Khôi phục checkpoint:',source.name,'| MiB:',round(source.stat().st_size/2**20,1),flush=True)
            digest=hashlib.sha256();temporary=target.with_suffix('.restore.tmp')
            with source.open('rb') as src,temporary.open('wb') as dst:
                while chunk:=src.read(4*2**20):dst.write(chunk);digest.update(chunk)
            assert temporary.stat().st_size==source.stat().st_size
            temporary.replace(target)
            restored.append(dict(path=str(target),sha256=digest.hexdigest(),bytes=target.stat().st_size))
        if (output/'weights/last.pt').exists() and not completed:
            job=json.loads(job_path.read_text())
            if '--resume' not in job['command']:job['command'].append('--resume')
            job['configuration']['resume_policy']='Finish pending validation, then resume native saved epoch/optimizer/scaler'
            job_path.write_text(json.dumps(job,ensure_ascii=False,indent=2))
            # A failed attempt is retained on Drive; permit a new attempt now.
            prior=control/'results'/job_name
            if prior.exists() and json.loads(prior.read_text()).get('stage')!='complete':
                attempts=control/'attempts';attempts.mkdir(exist_ok=True)
                prior.replace(attempts/f'{job_path.stem}_{time.time_ns()}.json')
            print('Sẽ tiếp tục từ checkpoint và chấm nốt validation còn thiếu.',flush=True)
        elif completed:
            print('Đã khôi phục trọng số YOLO hoàn tất để chạy các bước đánh giá sau.',flush=True)
        manifest=output/'restore_manifest.json'
        manifest.write_text(json.dumps(restored,indent=2))

if __name__=='__main__':restore()

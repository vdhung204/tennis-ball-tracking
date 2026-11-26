"""Foreground validation, frozen test comparison and previews for all three models."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time,zipfile
sys.path.insert(0,'/content/yolo_workspace')
from evaluate_phase3_tracking import fit,apply,HEATMAP_SEARCH_VERSION

ROOT=Path('/content/yolo_workspace')
LOCAL=Path('/content/phase3_evaluation')
OWN=Path(os.environ.get('TENNIS_RUN_DIR','/content/drive/MyDrive/tennis_cv_experiments_v3'))
SOURCE=Path('/content/drive/MyDrive/datasets/tennis_dataset')

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def sync(path):
    path=Path(path)
    for source in ([path] if path.is_file() else path.rglob('*')):
        if source.is_file() and not source.name.endswith('.tmp'):
            destination=OWN/'phase3_evaluation'/source.relative_to(LOCAL)
            destination.parent.mkdir(parents=True,exist_ok=True)
            temporary=destination.with_suffix(destination.suffix+'.sync.tmp')
            shutil.copy2(source,temporary);temporary.replace(destination)

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def status(stage,**details):
    value=dict(stage=stage,run_name='phase3_evaluation',timestamp=time.time(),**details)
    write(LOCAL/'status.json',value);sync(LOCAL/'status.json')
    write(Path('/content/phase2_runs/current_status.json'),value)

def registry():
    prior=Path('/content/phase2_runs')
    cases=[
        dict(tag='cnn_prior',model='cnn',baseline=True,checkpoint=str(SOURCE/'cnn_run_02_aug_ft05/epoch01_after_train.pt')),
        dict(tag='cnn_finetuned',model='cnn',baseline=False,checkpoint=str(prior/'cnn_balanced_probe_v2/weights/best.pt')),
        dict(tag='tracknet_prior',model='tracknet',baseline=True,checkpoint=str(SOURCE/'tracknetv2_run_01/epoch04.pt')),
        dict(tag='tracknet_finetuned',model='tracknet',baseline=False,checkpoint=str(prior/'tracknet_balanced_probe_v2/weights/best.pt')),
        dict(tag='yolo_prior',model='yolo',baseline=True,checkpoint=str(ROOT/'refine_low_lr_best_point_f1.pt')),
    ]
    for checkpoint in sorted((prior/'yolo_blur_scale_v2/weights').glob('epoch*.pt')):
        cases.append(dict(tag='yolo_'+checkpoint.stem,model='yolo',baseline=False,checkpoint=str(checkpoint)))
    if Path('/content/phase2_control/full_checkpoint_matrix_ready.json').exists():
        for model,run,epochs in [('cnn','cnn_balanced_probe_v2',[1,2]),('tracknet','tracknet_balanced_probe_v2',[1,3])]:
            for epoch in epochs:
                cases.append(dict(tag=f'{model}_epoch{epoch:02}',model=model,baseline=False,
                    checkpoint=str(prior/run/f'weights/epoch{epoch:02}.pt')))
    assert len([c for c in cases if c['model']=='yolo' and not c['baseline']])==3,'Finish all 3 YOLO epochs first'
    for case in cases:
        assert Path(case['checkpoint']).is_file(),case['checkpoint']
        case['sha256']=sha(case['checkpoint'])
    return cases

def cache(case,split,threshold=None):
    destination=LOCAL/'caches'/f'{case["tag"]}_{split}.jsonl'
    meta=destination.with_suffix('.metadata.json')
    if destination.exists() and meta.exists() and json.loads(meta.read_text())['sha256']==case['sha256']:return destination
    status('caching_'+split,model=case['model'],case=case['tag'])
    destination.parent.mkdir(parents=True,exist_ok=True)
    if case['model']=='yolo' and case['baseline']:
        old=ROOT/'candidates'/('val_refined.jsonl' if split=='val' else 'test_refined_frozen.jsonl')
        assert json.loads(old.with_suffix('.metadata.json').read_text())['sha256']==case['sha256']
        shutil.copy2(old,destination);shutil.copy2(old.with_suffix('.metadata.json'),meta)
    elif case['model']=='yolo':
        from cache_yolo_parallel import cache as generate
        generate(case['checkpoint'],split,destination,imgsz=1280,batch=16)
    else:
        from evaluate_heatmaps import evaluate
        evaluate(case['model'],case['checkpoint'],case['tag'],batch=8,split=split,threshold=threshold)
        original=Path('/content/phase2_runs/baselines')/f'{case["tag"]}_{split}.jsonl'
        shutil.copy2(original,destination);shutil.copy2(original.with_suffix('.metadata.json'),meta)
    assert json.loads(meta.read_text())['sha256']==case['sha256']
    sync(destination);sync(meta)
    return destination

def validate_models():
    cases=registry();write(LOCAL/'registry.json',cases);sync(LOCAL/'registry.json')
    for case in cases:
        destination=LOCAL/'validation'/case['tag']
        existing=destination/'tracker_selection.json'
        if existing.exists():
            prior_selection=json.loads(existing.read_text())
            same_model=prior_selection['cache_metadata']['sha256']==case['sha256']
            same_search=case['model']=='yolo' or prior_selection.get('search_version')==HEATMAP_SEARCH_VERSION
            if same_model and same_search:continue
        candidate_cache=cache(case,'val')
        status('validation_association',case=case['tag'],model=case['model'])
        if case['model']=='yolo' and case['baseline']:
            destination.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/'tennis_visualizer/tracker_selection.json',existing)
            report=apply(candidate_cache,destination,existing)
            assert abs(report['tracked']['f1']-.9426781704290274)<1e-10
        else:fit(candidate_cache,destination,heatmap=case['model']!='yolo')
        sync(destination)
    winners={}
    for model in ['cnn','tracknet','yolo']:
        choices=[c for c in cases if c['model']==model]
        baseline=next(c for c in choices if c['baseline'])
        def selection(c):return json.loads((LOCAL/'validation'/c['tag']/'tracker_selection.json').read_text())
        prior=selection(baseline)['validation_selected']
        eligible=[c for c in choices if selection(c)['validation_selected']['f1']>=prior['f1']+.002
                  and selection(c)['validation_selected']['recall']>=prior['recall']]
        winner=max(eligible,key=lambda c:selection(c)['validation_selected']['f1']) if eligible else baseline
        winners[model]=dict(case=winner,baseline=baseline,
            selection=str(LOCAL/'validation'/winner['tag']/'tracker_selection.json'),
            validation=selection(winner)['validation_selected'],
            baseline_validation=prior,retained_baseline=winner['baseline'])
    frozen=dict(selection_split='val',test_used_for_selection=False,
        minimum_validation_gain=.002,recall_must_not_drop_below_baseline=True,models=winners,
        frozen_at=time.time(),protocol='5px at 512x288; wrong localization counts FP+FN; common causal mask',
        input_budget=dict(cnn='3 RGB frames, 512x288',tracknet='3 RGB frames, 512x288',yolo='1 RGB frame, 1280 inference'),
        tracking='offline association uses future frames; no ground-truth coordinates or statuses used in association')
    write(LOCAL/'frozen_selection.json',frozen);sync(LOCAL/'frozen_selection.json')
    print('VALIDATION_FROZEN',json.dumps(frozen),flush=True)
    status('validation_frozen')

def score_test():
    frozen=json.loads((LOCAL/'frozen_selection.json').read_text())
    assert frozen['selection_split']=='val' and not frozen['test_used_for_selection']
    required={}
    for choice in frozen['models'].values():
        for role in ['baseline','case']:required[choice[role]['tag']]=choice[role]
    for tag,case in required.items():
        destination=LOCAL/'test'/tag
        if (destination/'test_tracking_metrics.json').exists():continue
        selection=LOCAL/'validation'/tag/'tracker_selection.json'
        threshold=json.loads(selection.read_text())['raw_threshold']
        candidate_cache=cache(case,'test',threshold=threshold)
        status('frozen_test_scoring',case=tag,model=case['model'])
        report=apply(candidate_cache,destination,selection)
        sync(destination)
        print('FROZEN_TEST_RESULT',tag,json.dumps(report),flush=True)
    status('test_complete')

def report_and_render():
    import cv2
    from render_tennis_visualizer import render
    frozen=json.loads((LOCAL/'frozen_selection.json').read_text());rows=[]
    for model,choice in frozen['models'].items():
        for role in ['baseline','case']:
            case=choice[role];tag=case['tag']
            val=json.loads((LOCAL/'validation'/tag/'val_tracking_metrics.json').read_text())
            test=json.loads((LOCAL/'test'/tag/'test_tracking_metrics.json').read_text())
            rows.append(dict(model=model,role=role,case=tag,validation_raw_f1=val['raw']['f1'],
                validation_tracked_f1=val['tracked']['f1'],test_raw_f1=test['raw']['f1'],
                test_tracked_f1=test['tracked']['f1'],test_precision=test['tracked']['precision'],
                test_recall=test['tracked']['recall'],test_fn=test['tracked']['fn'],test_fp=test['tracked']['fp'],
                interpolated_frames=test['interpolated_frames']))
    write(LOCAL/'comparison.json',rows)
    with (LOCAL/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sync(LOCAL/'comparison.json');sync(LOCAL/'comparison.csv')
    calibration=ROOT/'tennis_visualizer/court_calibration.json'
    source=json.loads(Path('/content/tennis_yolo/audit.json').read_text())['source_root']
    rally_ids=['ytb_001_r001','ytb_001_r011','ytb_001_r022']
    reference=[json.loads(line) for line in (ROOT/'candidates/test_refined_frozen.jsonl').read_text().splitlines()]
    reference=[f for f in reference if f['rally'] in rally_ids]
    image_cache={}
    if len(reference)*1280*720*3<=2*2**30:
        def key(frame):return frame['video'],frame['rally'],frame['frame_id']
        def decode(frame):
            image=cv2.imread(str(Path(source)/frame['image_source']))
            if image is None:raise FileNotFoundError(frame['image_source'])
            return cv2.resize(image,(1280,720),interpolation=cv2.INTER_LINEAR)
        print('Chuẩn bị ảnh preview dùng chung cho ba mô hình:',len(reference),'frame',flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for frame,image in zip(reference,pool.map(decode,reference)):image_cache[key(frame)]=image
        # The renderer draws in place; each model must start with clean pixels.
        def frame_loader(frame):return image_cache[key(frame)].copy()
    else:frame_loader=None
    for model,choice in frozen['models'].items():
        tag=choice['case']['tag'];destination=LOCAL/'previews'/f'{model}_test.mp4'
        if destination.exists() and destination.with_suffix('.json').exists():continue
        status('rendering_preview',model=model,case=tag)
        frames=[json.loads(line) for line in (LOCAL/'caches'/f'{tag}_test.jsonl').read_text().splitlines()]
        points=json.loads((LOCAL/'test'/tag/'test_tracking_points.json').read_text())
        players=[json.loads(line) for line in (ROOT/'candidates/test_players_demo.jsonl').read_text().splitlines()]
        render(source,frames,points,players,calibration,destination,
               rallies=rally_ids,frame_loader=frame_loader)
        for p in destination.parent.glob(destination.stem+'.*'):sync(p)
    summary=dict(stage='evaluation_complete',comparison=rows,selection=frozen,completed_at=time.time(),
        court='manual calibration, unchanged',players='COCO YOLO11s person model, unchanged',
        heldout_test_policy='All winners/configurations frozen before test; no retuning after seeing test')
    write(LOCAL/'summary.json',summary);sync(LOCAL/'summary.json')
    status('evaluation_complete')
    print('THREE_MODEL_COMPARISON',json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['validation','test','report','validation_then_test'],required=True)
    args=p.parse_args();LOCAL.mkdir(exist_ok=True)
    if args.stage=='validation_then_test':
        deadline=time.monotonic()+20*60
        while not Path('/content/phase2_control/full_checkpoint_matrix_ready.json').exists():
            assert time.monotonic()<deadline,'Finish the saved-epoch transfer before test'
            if Path('/content/phase2_full_checkpoint_matrix_parts.json').exists():
                subprocess.run([sys.executable,'/content/phase2_tools/finish_checkpoint_matrix.py'],check=True)
                continue
            print('Đang chờ xác minh các checkpoint đã train để hoàn tất chọn trên validation...',flush=True)
            time.sleep(10)
        validate_models();score_test()
    else:{'validation':validate_models,'test':score_test,'report':report_and_render}[args.stage]()

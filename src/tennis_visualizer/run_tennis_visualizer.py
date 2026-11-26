"""Run the frozen offline tennis visualizer on an unannotated fixed-camera video."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import time
import tempfile
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).parent/'yolo_config'))
import cv2
from ultralytics import YOLO,settings
from cache_yolo_candidates import extract_candidates
from temporal_ball_tracker import associate,fill_short_gaps
from evaluate_temporal_candidates import raw_points
from render_tennis_visualizer import render


def run(video,camera,output,ball_weights,person_weights,selection,calibration,device='0'):
    if Path(video).resolve()==Path(output).resolve():
        raise ValueError('Output must differ from the input video; the source is preserved')
    if Path(output).suffix.lower()!='.mp4':
        raise ValueError('The generated video output must use the .mp4 extension')
    pipeline_start=time.time()
    settings.update({'sync':False})
    configuration=json.loads(Path(selection).read_text())
    model_hash=hashlib.sha256(Path(ball_weights).read_bytes()).hexdigest()
    source_hash=configuration['cache_metadata']['sha256']
    manifest_path=Path(ball_weights).parent.parent/'deployment_manifest.json'
    if model_hash!=source_hash:
        if not manifest_path.exists():raise ValueError('Weight file does not match frozen selection')
        manifest=json.loads(manifest_path.read_text())
        if manifest['deploy_checkpoint_sha256']!=model_hash or manifest['source_checkpoint_sha256']!=source_hash:
            raise ValueError('Deployment weights do not match the validated model')
    if camera not in json.loads(Path(calibration).read_text())['videos']:
        raise ValueError('A fixed-camera court calibration is required for this camera')
    video=Path(video)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    capture=cv2.VideoCapture(str(video))
    if not capture.isOpened():raise ValueError('Could not open input video')
    source_fps=capture.get(cv2.CAP_PROP_FPS)
    if not 1<=source_fps<=240:raise ValueError('Input video has invalid FPS metadata')
    fps=source_fps
    ball_model=YOLO(str(ball_weights))
    player_model=YOLO(str(person_weights))
    assert ball_model.model.nc==1 and ball_model.names[0]=='tennis_ball'
    assert player_model.names[0]=='person'
    batch=configuration['cache_metadata']['batch']
    imgsz=configuration['cache_metadata']['imgsz']
    precision=32 if str(device)=='cpu' else 16
    cv2.setNumThreads(1)
    frames=[]
    player_frames=[]
    original_indexes=[]
    previous=None
    source_index=0
    pending=[]
    pending_indexes=[]
    began=time.time()
    def process_batch():
        nonlocal previous
        if not pending:return
        ball_results=ball_model.predict(pending,imgsz=imgsz,batch=batch,device=device,quantize=precision,
                                        conf=.001,iou=.7,max_det=20,verbose=False)
        player_results=player_model.predict(pending,imgsz=imgsz,batch=batch,device=device,quantize=precision,
                                            conf=.1,iou=.7,max_det=30,classes=[0],verbose=False)
        for ball_result,person_result,original_index in zip(ball_results,player_results,pending_indexes):
            candidates,previous=extract_candidates(ball_result,previous)
            people,_=extract_candidates(person_result,None)
            height,width=ball_result.orig_shape
            frame_id=len(frames)
            record=dict(video=camera,rally='input_video',frame_id=frame_id,width=width,height=height,
                        source_frame=original_index,source_time=original_index/source_fps,image_source=video.name)
            frames.append(dict(record,candidates=candidates))
            player_frames.append(dict(record,candidates=people))
            original_indexes.append(original_index)
        pending.clear()
        pending_indexes.clear()
        if len(frames)%160==0:print(f'Inference: {len(frames)} frames | {time.time()-began:.1f}s',flush=True)
    while True:
        ok,image=capture.read()
        if not ok:break
        pending.append(image)
        pending_indexes.append(source_index)
        if len(pending)>=batch:process_batch()
        source_index+=1
    process_batch()
    capture.release()
    if not frames:raise ValueError('Input video has no readable frames')
    inference_seconds=time.time()-began
    if configuration['method']=='raw':points=raw_points(frames,configuration['raw_threshold'])
    else:
        points=associate(frames,**configuration['parameters'])
        if configuration['max_gap']:points=fill_short_gaps(points,max_gap=configuration['max_gap'])
    output.with_suffix('.points.json').write_text(json.dumps(points))
    # Decode the original a second time rather than retaining full-resolution
    # frames or materializing a large extracted-image directory.
    reader=cv2.VideoCapture(str(video))
    next_index=0
    def frame_loader(frame):
        nonlocal next_index
        target=frame['source_frame']
        image=None
        while next_index<=target:
            ok,image=reader.read()
            if not ok:raise RuntimeError('Input video ended during rendering')
            next_index+=1
        return image
    render(None,frames,points,player_frames,calibration,output,fps=fps,
           frame_loader=frame_loader,source_timing_verified=True)
    reader.release()
    # Preserve an optional original audio stream in the generated output only.
    descriptor,temporary_path=tempfile.mkstemp(prefix=output.stem+'_mux_',suffix='.mp4',dir=output.parent)
    os.close(descriptor)
    audio_output=Path(temporary_path)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(output),'-i',str(video),
                    '-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac',str(audio_output)],check=True)
    audio_output.replace(output)
    report=json.loads(output.with_suffix('.json').read_text())
    total_seconds=time.time()-pipeline_start
    report.update(source_video=video.name,source_fps=source_fps,output_fps=fps,
                  inference_fps=len(frames)/inference_seconds,
                  end_to_end_fps=len(frames)/total_seconds,
                  inference_seconds=inference_seconds,total_seconds=total_seconds,
                  offline_association=True,ball_checkpoint_sha256=model_hash,
                  annotations_used_for_inference=False)
    output.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('VISUALIZER COMPLETE',json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',required=True)
    parser.add_argument('--camera',required=True,help='Fixed-camera key in court_calibration.json')
    parser.add_argument('--output',required=True)
    parser.add_argument('--ball-weights',default=str(root/'weights/ball_yolo11s.pt'))
    parser.add_argument('--person-weights',default=str(root/'weights/yolo11s.pt'))
    parser.add_argument('--selection',default=str(root/'tracker_selection.json'))
    parser.add_argument('--calibration',default=str(root/'court_calibration.json'))
    parser.add_argument('--device',default='0')
    run(**vars(parser.parse_args()))

"""Render ball tracking, two player tracks, calibrated court and a mini-court."""
from pathlib import Path
from collections import deque
import argparse
import csv
import json
import math
import subprocess
import os
import tempfile
import cv2
import numpy as np
from court_geometry import CourtGeometry,draw_minicourt
from select_court_players import select_players


def render(source_root,ball_frames,points,player_frames,calibration,output,rallies=None,fps=30,
           frame_loader=None,source_timing_verified=False):
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    lookup={(p['video'],p['rally'],p['frame_id']):p for p in points}
    videos=sorted({frame['video'] for frame in ball_frames})
    geometries={v:CourtGeometry(calibration,v) for v in videos}
    players=select_players(player_frames,geometries)
    groups={}
    for frame in ball_frames:
        if rallies and frame['rally'] not in rallies:continue
        groups.setdefault((frame['video'],frame['rally']),[]).append(frame)
    descriptor,temporary_path=tempfile.mkstemp(prefix=output.stem+'_render_',suffix='.mp4',dir=output.parent)
    os.close(descriptor)
    raw=Path(temporary_path)
    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,720))
    if not writer.isOpened():raise RuntimeError('Video encoder unavailable')
    frame_count=0
    measured_count=interpolated_count=missing_count=0
    preview_frames=[]
    for (video,rally),sequence in sorted(groups.items()):
        geometry=geometries[video]
        trail=deque(maxlen=18)
        last_id=None
        for frame in sorted(sequence,key=lambda f:f['frame_id']):
            image=(frame_loader(frame) if frame_loader is not None else cv2.imread(str(Path(source_root)/frame['image_source'])))
            if image is None:raise FileNotFoundError(frame['image_source'])
            image=cv2.resize(image,(1280,720),interpolation=cv2.INTER_LINEAR)
            geometry.draw(image)
            key=(video,rally,frame['frame_id'])
            person_tracks=players.get(key,[])
            for player in person_tracks:
                x1,y1,x2,y2=[round(v) for v in player['xyxy']]
                cv2.rectangle(image,(x1,y1),(x2,y2),tuple(player['color']),2,cv2.LINE_AA)
                cv2.putText(image,f'P{player["id"]}',(x1,max(14,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,
                            tuple(player['color']),1,cv2.LINE_AA)
            point=lookup.get(key)
            xy=(point['pred_x']*2.5,point['pred_y']*2.5) if point and point['pred_x'] is not None else None
            if xy is None or last_id is None or frame['frame_id']!=last_id+1 or (
                    trail and math.dist(xy,trail[-1])>160):
                trail.clear()
            if xy is not None:
                trail.append(xy)
                values=list(trail)
                for index,(a,b) in enumerate(zip(values,values[1:])):
                    alpha=(index+1)/max(1,len(values)-1)
                    color=(int(90+165*alpha),0,int(80+150*alpha))
                    cv2.line(image,tuple(round(v) for v in a),tuple(round(v) for v in b),color,2,cv2.LINE_AA)
                center=tuple(round(v) for v in xy)
                if point.get('point_type')=='interpolated':
                    interpolated_count+=1
                    cv2.circle(image,center,4,(200,100,190),1,cv2.LINE_AA)
                else:
                    measured_count+=1
                    cv2.circle(image,center,4,(255,0,230),-1,cv2.LINE_AA)
                cv2.circle(image,center,5,(255,255,255),1,cv2.LINE_AA)
            else:missing_count+=1
            draw_minicourt(image,geometry,person_tracks,xy)
            overlay=image.copy()
            cv2.rectangle(overlay,(988,7),(1268,39),(22,30,38),-1)
            image=cv2.addWeighted(overlay,.8,image,.2,0)
            cv2.putText(image,'TENNIS VISUALIZER',(1004,28),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
            writer.write(image)
            if frame_count%120==0:preview_frames.append(image.copy())
            frame_count+=1
            last_id=frame['frame_id']
    writer.release()
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(raw),'-c:v','libx264',
                    '-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
    raw.unlink()
    if preview_frames:
        sample=preview_frames[len(preview_frames)//2]
        cv2.imwrite(str(output.with_suffix('.jpg')),sample)
    report=dict(frames=frame_count,render_fps=fps,source_fps_metadata_available=source_timing_verified,
                timing_basis='input_video_metadata' if source_timing_verified else 'declared_dataset_playback_rate',
                measured_ball_frames=measured_count,interpolated_ball_frames=interpolated_count,missing_ball_frames=missing_count,
                court_calibration='manual fixed-camera correspondences',
                minicourt_ball='ground-plane homography projection of image location, not 3-D position or bounce estimate',
                player_detection='COCO pretrained YOLO person detections associated by court half and motion',
                rallies=[list(key) for key in sorted(groups)])
    output.with_suffix('.json').write_text(json.dumps(report,indent=2))
    player_records=[dict(video=video,rally=rally,frame_id=frame_id,players=tracks)
                    for (video,rally,frame_id),tracks in sorted(players.items())
                    if (video,rally) in groups]
    output.with_suffix('.players.json').write_text(json.dumps(player_records))
    print(json.dumps(dict(output=str(output),**report)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-root',required=True)
    parser.add_argument('--ball-cache',required=True)
    parser.add_argument('--points',required=True)
    parser.add_argument('--player-cache',required=True)
    parser.add_argument('--calibration',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--rallies',nargs='*')
    args=vars(parser.parse_args())
    args['ball_frames']=[json.loads(line) for line in Path(args.pop('ball_cache')).read_text().splitlines()]
    args['player_frames']=[json.loads(line) for line in Path(args.pop('player_cache')).read_text().splitlines()]
    args['points']=json.loads(Path(args['points']).read_text())
    render(**args)

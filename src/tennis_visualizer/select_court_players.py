"""Associate two COCO person detections with opposite halves of a fixed court."""
from collections import defaultdict
import math

PLAYER_COLORS={0:(0,170,255),1:(255,220,0)}


def select_players(frames,geometries):
    groups=defaultdict(list)
    for frame in frames:groups[(frame['video'],frame['rally'])].append(frame)
    outputs={}
    for (video,rally),sequence in sorted(groups.items()):
        geometry=geometries[video]
        previous={}
        for frame in sorted(sequence,key=lambda f:f['frame_id']):
            options={0:[],1:[]}
            width,height=frame['width'],frame['height']
            for candidate in frame['candidates']:
                box=[v*(geometry.width/width if index%2==0 else geometry.height/height)
                     for index,v in enumerate(candidate['xyxy'])]
                foot=((box[0]+box[2])/2,box[3])
                x,y=geometry.project_image([foot])[0]
                if not (-2.5<=x<=13.47 and -4<=y<=27.77):continue
                side=int(y>=11.885)
                old=previous.get(side)
                if old and frame['frame_id']-old['frame_id']<=5:
                    dt=frame['frame_id']-old['frame_id']
                    distance=math.hypot(x-old['world'][0],y-old['world'][1])
                    if distance>2.5+dt*.6:continue
                    cost=distance-1.5*candidate['confidence']
                else:
                    target_y=24.5 if side else -.7
                    cost=.5*(x-5.485)**2+.2*(y-target_y)**2-4*candidate['confidence']
                options[side].append((cost,box,[float(x),float(y)],candidate['confidence']))
            players=[]
            for side in [0,1]:
                if options[side]:
                    _,box,world,confidence=min(options[side],key=lambda entry:entry[0])
                    previous[side]=dict(frame_id=frame['frame_id'],world=world,xyxy=box)
                    players.append(dict(id=side+1,xyxy=box,world=world,confidence=confidence,
                                        color=PLAYER_COLORS[side],point_type='measured'))
                elif side in previous and frame['frame_id']-previous[side]['frame_id']<=2:
                    players.append(dict(id=side+1,xyxy=previous[side]['xyxy'],world=previous[side]['world'],
                                        confidence=None,color=PLAYER_COLORS[side],point_type='held'))
            outputs[(video,rally,frame['frame_id'])]=players
    return outputs

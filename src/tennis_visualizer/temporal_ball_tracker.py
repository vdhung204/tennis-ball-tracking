"""Offline association of detector candidates using motion and appearance.

No annotation coordinates or visibility states enter tracking. Each rally and
frame discontinuity starts a new sequence. Missing states remain explicit.
"""
from collections import defaultdict
import math
import numpy as np


def track_segment(frames,min_conf=.05,acceleration_weight=.5,motion_weight=.5,
                  color_weight=0.,speed_weight=.05,switch_cost=.5,top_k=10):
    if not frames:return []
    positions=[]
    emissions=[]
    candidates=[]
    for frame in frames:
        available=sorted(frame['candidates'],key=lambda c:c['confidence'],reverse=True)[:top_k]
        available=[c for c in available if all(math.isfinite(c[k]) for k in ['x','y','confidence']) and c['confidence']>0]
        points=np.asarray([[c['x'],c['y']] for c in available]+[[np.nan,np.nan]],np.float64)
        scores=[]
        for candidate in available:
            motion=candidate.get('motion')
            motion_term=(np.clip(math.log((motion+.0005)/.015),-2,2) if motion is not None else 0.)
            size=max(candidate.get('w',1),candidate.get('h',1))
            size_penalty=.5*max(0.,math.log(max(size,1)/10))
            scores.append(math.log(candidate['confidence']/min_conf)+motion_weight*motion_term+
                          color_weight*(candidate.get('yellow',0)-.15)-size_penalty)
        candidates.append(available+[None])
        positions.append(points)
        emissions.append(np.asarray(scores+[0.],np.float64))
    def first_order(previous,current):
        valid_previous=np.isfinite(previous[:,0])
        valid_current=np.isfinite(current[:,0])
        distance=np.linalg.norm(current[None,:,:]-previous[:,None,:],axis=2)
        cost=speed_weight*np.minimum(np.nan_to_num(distance),100)/10
        cost+=(valid_previous[:,None]!=valid_current[None,:])*switch_cost
        return cost
    if len(frames)==1:
        indexes=[int(emissions[0].argmax())]
    else:
        scores=emissions[0][:,None]+emissions[1][None,:]-first_order(positions[0],positions[1])
        back={}
        for t in range(2,len(frames)):
            a,b,c=positions[t-2:t+1]
            acceleration=np.linalg.norm(c[None,None,:,:]-2*b[None,:,None,:]+a[:,None,None,:],axis=3)
            residual=np.nan_to_num(acceleration)/6
            robust=np.where(residual<=1,.5*residual**2,np.minimum(residual-.5,8))
            candidate_scores=scores[:,:,None]-acceleration_weight*robust
            back[t]=candidate_scores.argmax(axis=0).astype(np.uint8)
            scores=candidate_scores.max(axis=0)+emissions[t][None,:]-first_order(b,c)
        previous,current=np.unravel_index(scores.argmax(),scores.shape)
        indexes=[None]*len(frames)
        indexes[-2],indexes[-1]=int(previous),int(current)
        for t in range(len(frames)-1,1,-1):
            older=int(back[t][previous,current])
            indexes[t-2]=older
            previous,current=older,previous
    result=[]
    for frame,available,index in zip(frames,candidates,indexes):
        candidate=available[index]
        result.append(dict(video=frame['video'],rally=frame['rally'],frame_id=frame['frame_id'],
                           pred_x=candidate['x'] if candidate else None,
                           pred_y=candidate['y'] if candidate else None,
                           confidence=candidate['confidence'] if candidate else 0.,
                           point_type='measured' if candidate else 'missing',
                           candidate_rank=(index+1) if candidate else None))
    return result


def associate(frames,**parameters):
    groups=defaultdict(list)
    for frame in frames:groups[(frame['video'],frame['rally'])].append(frame)
    result=[]
    for key,sequence in sorted(groups.items()):
        sequence=sorted(sequence,key=lambda f:f['frame_id'])
        segment=[]
        for frame in sequence:
            if segment and frame['frame_id']!=segment[-1]['frame_id']+1:
                result.extend(track_segment(segment,**parameters))
                segment=[]
            segment.append(frame)
        result.extend(track_segment(segment,**parameters))
    return result


def fill_short_gaps(points,max_gap=2,max_speed=60):
    """Interpolate only bounded short gaps, retaining an explicit inferred flag."""
    result=[dict(point) for point in points]
    i=0
    while i<len(result):
        if result[i]['pred_x'] is not None:
            i+=1
            continue
        start=i
        while i<len(result) and result[i]['pred_x'] is None:i+=1
        if start==0 or i==len(result) or i-start>max_gap:continue
        before,after=result[start-1],result[i]
        if (before['video'],before['rally'])!=(after['video'],after['rally']):continue
        dt=after['frame_id']-before['frame_id']
        if dt!=i-start+1 or math.hypot(after['pred_x']-before['pred_x'],after['pred_y']-before['pred_y'])/dt>max_speed:continue
        for j in range(start,i):
            alpha=(j-start+1)/dt
            result[j].update(pred_x=(1-alpha)*before['pred_x']+alpha*after['pred_x'],
                             pred_y=(1-alpha)*before['pred_y']+alpha*after['pred_y'],
                             confidence=min(before['confidence'],after['confidence']),point_type='interpolated')
    return result

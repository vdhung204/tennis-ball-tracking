"""Fixed-camera court projection; ball projections are not 3-D locations."""
from pathlib import Path
import json
import cv2
import numpy as np

COURT_WIDTH=10.97
COURT_LENGTH=23.77
SINGLES_LEFT=1.37
SINGLES_RIGHT=9.60
FAR_SERVICE=5.485
NEAR_SERVICE=18.285
COURT_LINES=[((0,0),(COURT_WIDTH,0)),((0,COURT_LENGTH),(COURT_WIDTH,COURT_LENGTH)),
             ((0,0),(0,COURT_LENGTH)),((COURT_WIDTH,0),(COURT_WIDTH,COURT_LENGTH)),
             ((SINGLES_LEFT,0),(SINGLES_LEFT,COURT_LENGTH)),
             ((SINGLES_RIGHT,0),(SINGLES_RIGHT,COURT_LENGTH)),
             ((SINGLES_LEFT,FAR_SERVICE),(SINGLES_RIGHT,FAR_SERVICE)),
             ((SINGLES_LEFT,NEAR_SERVICE),(SINGLES_RIGHT,NEAR_SERVICE)),
             ((COURT_WIDTH/2,FAR_SERVICE),(COURT_WIDTH/2,NEAR_SERVICE))]
KEYPOINTS=[(x,y) for y in [0,COURT_LENGTH] for x in [0,SINGLES_LEFT,SINGLES_RIGHT,COURT_WIDTH]]+[
           (x,y) for y in [FAR_SERVICE,NEAR_SERVICE] for x in [SINGLES_LEFT,COURT_WIDTH/2,SINGLES_RIGHT]]


class CourtGeometry:
    def __init__(self,calibration,video,width=1280,height=720):
        config=json.loads(Path(calibration).read_text())['videos'][video]
        reference_width,reference_height=config['reference_size']
        pixels=np.asarray(config['image_points'],np.float64)*[width/reference_width,height/reference_height]
        metres=np.asarray(config['court_points'],np.float64)
        self.image_to_world,_=cv2.findHomography(pixels,metres,method=0)
        if self.image_to_world is None or not np.isfinite(self.image_to_world).all():
            raise ValueError('Invalid court calibration')
        self.world_to_image=np.linalg.inv(self.image_to_world)
        self.width,self.height=width,height
        errors=np.linalg.norm(self.project_world(metres)-pixels,axis=1)
        if errors.max()>3:raise ValueError('Calibration reprojection error exceeds 3 pixels')
    def project_world(self,points):
        return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(-1,1,2),self.world_to_image).reshape(-1,2)
    def project_image(self,points):
        return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(-1,1,2),self.image_to_world).reshape(-1,2)
    def draw(self,image):
        for first,second in COURT_LINES:
            a,b=self.project_world([first,second])
            if np.max(np.abs([a,b]))<1e5:
                cv2.line(image,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(0,225,255),1,cv2.LINE_AA)
        for point in self.project_world(KEYPOINTS):
            x,y=np.rint(point).astype(int)
            if 0<=x<self.width and 0<=y<self.height:
                cv2.circle(image,(x,y),4,(45,55,65),-1,cv2.LINE_AA)
                cv2.circle(image,(x,y),3,(250,250,250),-1,cv2.LINE_AA)
        return image


def draw_minicourt(image,geometry,players,ball=None):
    height,width=image.shape[:2]
    panel_width,panel_height=166,350
    left,top=width-panel_width-12,height-panel_height-12
    overlay=image.copy()
    cv2.rectangle(overlay,(left,top),(left+panel_width,top+panel_height),(28,36,44),-1)
    image[:]=cv2.addWeighted(overlay,.9,image,.1,0)
    border_x,border_y=left+22,top+40
    scale=min((panel_width-44)/COURT_WIDTH,(panel_height-75)/COURT_LENGTH)
    def panel_point(point):return (round(border_x+point[0]*scale),round(border_y+point[1]*scale))
    for first,second in COURT_LINES:
        cv2.line(image,panel_point(first),panel_point(second),(210,220,225),1,cv2.LINE_AA)
    cv2.line(image,panel_point((0,COURT_LENGTH/2)),panel_point((COURT_WIDTH,COURT_LENGTH/2)),(240,240,240),1,cv2.LINE_AA)
    cv2.putText(image,'COURT VIEW',(left+20,top+23),cv2.FONT_HERSHEY_SIMPLEX,.42,(245,245,245),1,cv2.LINE_AA)
    for player in players:
        x1,y1,x2,y2=player['xyxy']
        world=geometry.project_image([((x1+x2)/2,y2)])[0]
        # Court margins remain visible; points are not clamped onto a false line.
        if -1<=world[0]<=COURT_WIDTH+1 and -2.8<=world[1]<=COURT_LENGTH+2.8:
            cv2.circle(image,panel_point(world),4,tuple(player['color']),-1,cv2.LINE_AA)
    if ball is not None:
        world=geometry.project_image([ball])[0]
        if -1<=world[0]<=COURT_WIDTH+1 and -2.8<=world[1]<=COURT_LENGTH+2.8:
            cv2.circle(image,panel_point(world),3,(255,0,230),-1,cv2.LINE_AA)
    cv2.putText(image,'2D projection',(left+20,top+panel_height-9),cv2.FONT_HERSHEY_SIMPLEX,.33,(210,215,220),1,cv2.LINE_AA)

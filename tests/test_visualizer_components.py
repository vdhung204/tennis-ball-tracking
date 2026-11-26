"""Meaningful contract checks; no model weights or GPU required."""
from pathlib import Path
import sys
import unittest
import numpy as np
root=Path(__file__).resolve().parents[1]
module_dir=root/'src/tennis_visualizer'
if not module_dir.exists():module_dir=root/'outputs'
if not module_dir.exists():module_dir=root
sys.path.insert(0,str(module_dir))
from temporal_ball_tracker import associate,fill_short_gaps
from select_court_players import select_players
from court_geometry import CourtGeometry
from yolo_point_metrics import score_rows,select_validation_threshold

class TrackerContracts(unittest.TestCase):
    def test_uses_coherence_without_annotations(self):
        frames=[dict(video='v',rally='r',frame_id=i,candidates=[
            dict(x=200.,y=100.,confidence=.8,motion=0.,yellow=0.,w=2,h=2),
            dict(x=float(20+5*i),y=40.,confidence=.5,motion=.1,yellow=.8,w=2,h=2)]) for i in range(8)]
        actual=associate(frames,motion_weight=1.,color_weight=.5)
        changed=[dict(f,gt_x=-1000,gt_y=999,status='uncertain') for f in frames]
        self.assertEqual(actual,associate(changed,motion_weight=1.,color_weight=.5))
        self.assertTrue(all(point['candidate_rank']==2 for point in actual))
    def test_does_not_create_positions_for_empty_detector(self):
        frames=[dict(video='v',rally='r',frame_id=i,candidates=[]) for i in range(5)]
        self.assertTrue(all(p['pred_x'] is None for p in associate(frames)))
    def test_interpolation_does_not_cross_rally_or_long_gap(self):
        points=[dict(video='v',rally='r',frame_id=i,pred_x=float(i),pred_y=0.,confidence=.8,point_type='measured') for i in range(7)]
        points[2].update(pred_x=None,pred_y=None,point_type='missing')
        self.assertEqual(fill_short_gaps(points)[2]['point_type'],'interpolated')
        points[3]['rally']='different'
        self.assertIsNone(fill_short_gaps(points)[2]['pred_x'])
        points[3]['rally']='r'
        for i in [3,4]:points[i].update(pred_x=None,pred_y=None,point_type='missing')
        self.assertIsNone(fill_short_gaps(points)[2]['pred_x'])

class ScoringContracts(unittest.TestCase):
    def test_wrong_location_counts_fp_and_fn(self):
        metric=score_rows([dict(status='visible',gt_x=0.,gt_y=0.,pred_x=20.,pred_y=20.,confidence=.8)],.5)
        self.assertEqual((metric['tp'],metric['fp'],metric['fn']),(0,1,1))
    def test_exact_five_pixel_boundary_and_uncertain(self):
        row=dict(status='visible',gt_x=0.,gt_y=0.,pred_x=3.,pred_y=4.,confidence=.5)
        self.assertEqual(score_rows([row],.5)['tp'],1)
        with self.assertRaises(ValueError):score_rows([dict(row,status='uncertain')],.5)
    def test_threshold_ties_are_applied_together(self):
        rows=[dict(status='visible',gt_x=0.,gt_y=0.,pred_x=0.,pred_y=0.,confidence=.5),
              dict(status='out_of_frame',gt_x=None,gt_y=None,pred_x=10.,pred_y=10.,confidence=.5)]
        metric=select_validation_threshold(rows)
        self.assertEqual((metric['tp'],metric['fp']),(1,1))

class GeometryAndPlayerContracts(unittest.TestCase):
    def test_projection_round_trip_for_both_cameras(self):
        for video in ['video_001','video_005']:
            geometry=CourtGeometry(module_dir/'court_calibration.json',video)
            points=np.asarray([[0.,0.],[5.485,11.885],[10.97,23.77]])
            np.testing.assert_allclose(geometry.project_image(geometry.project_world(points)),points,atol=1e-7)
    def test_person_association_rejects_staff_and_expires_held_boxes(self):
        class Geometry:
            width,height=1280,720
            def project_image(self,points):return np.asarray(points)/[100,30]
        def candidate(box,confidence):return dict(xyxy=box,confidence=confidence)
        far=candidate([450,0,550,30],.6)
        near=candidate([400,500,600,720],.8)
        staff=candidate([0,50,100,150],.99)
        frames=[dict(video='v',rally='r',frame_id=i,width=1280,height=720,
                     candidates=[far,near,staff] if i==0 else [near,staff]) for i in range(4)]
        players=select_players(frames,{'v':Geometry()})
        first=players[('v','r',0)]
        self.assertEqual(first[0]['xyxy'],far['xyxy'])
        self.assertEqual([p['id'] for p in first],[1,2])
        self.assertEqual([p['id'] for p in players[('v','r',3)]],[2])

if __name__=='__main__':unittest.main()

import numpy as np
import pytest
from src.tile_generator import TileGenerator
from src.motion_analyzer import MotionAnalyzer
from src.roi_selector import ROISelector

def test_motion_score_detects_changed_tile():
    prev=np.zeros((100,100,3),dtype=np.uint8); curr=prev.copy(); curr[:50,:50]=255
    tiles=TileGenerator(2,2).generate_tiles(curr)
    scores=MotionAnalyzer(pixel_threshold=20,blur_kernel=1).calculate_scores(prev,curr,tiles)
    assert scores[0] > 0.9 and scores[1] == scores[2] == scores[3] == 0.0

def test_no_motion_gives_zero_scores():
    frame=np.zeros((100,100,3),dtype=np.uint8); tiles=TileGenerator(2,2).generate_tiles(frame)
    scores=MotionAnalyzer(blur_kernel=1).calculate_scores(frame,frame,tiles)
    assert all(v==0.0 for v in scores.values())

def test_top_k_selects_highest_scores():
    tiles=TileGenerator(2,2).generate_tiles(np.zeros((100,100,3),dtype=np.uint8))
    selected,rejected,ranked=ROISelector(2).select(tiles,{0:.1,1:.8,2:.3,3:.9})
    assert [t["tile_id"] for t in selected]==[1,3]
    assert [t["tile_id"] for t in rejected]==[0,2]
    assert ranked==[3,1,2,0]

def test_ties_are_deterministic():
    tiles=TileGenerator(2,2).generate_tiles(np.zeros((100,100,3),dtype=np.uint8))
    selected,_,ranked=ROISelector(2).select(tiles,{0:.5,1:.5,2:.5,3:.5})
    assert ranked==[0,1,2,3] and [t["tile_id"] for t in selected]==[0,1]

def test_top_k_cannot_exceed_tile_count():
    tiles=TileGenerator(2,2).generate_tiles(np.zeros((100,100,3),dtype=np.uint8))
    selected,rejected,_=ROISelector(10).select(tiles,{0:.1,1:.2,2:.3,3:.4})
    assert len(selected)==4 and len(rejected)==0

def test_missing_score_raises_error():
    tiles=TileGenerator(2,2).generate_tiles(np.zeros((100,100,3),dtype=np.uint8))
    with pytest.raises(ValueError): ROISelector(2).select(tiles,{0:.1})

def test_mismatched_dimensions_raise_error():
    prev=np.zeros((100,100,3),dtype=np.uint8); curr=np.zeros((80,100,3),dtype=np.uint8)
    tiles=TileGenerator(2,2).generate_tiles(prev)
    with pytest.raises(ValueError): MotionAnalyzer().calculate_scores(prev,curr,tiles)

def test_invalid_frame_raises_error():
    tiles=TileGenerator(2,2).generate_tiles(np.zeros((100,100,3),dtype=np.uint8))
    with pytest.raises(ValueError): MotionAnalyzer().calculate_scores(None,np.zeros((100,100)),tiles)

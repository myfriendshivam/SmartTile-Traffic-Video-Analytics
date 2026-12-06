from src.evaluator import box_iou, uniform_indices, recall_for, load_annotations

def test_iou():
    assert box_iou([0,0,10,10],[0,0,10,10]) == 1

def test_uniform_tiles_are_distributed():
    x=uniform_indices(16,6)
    assert len(x)==6 and x[0]==0 and x[-1]==15 and len(set(x))==6

def test_recall_class_aware():
    p=[{"box":[0,0,10,10],"label":"car"}]
    g=[{"box":[0,0,10,10],"label":"car"}]
    assert recall_for(p,g,.5)==(1.0,1,1)

def test_wrong_class_not_matched():
    p=[{"box":[0,0,10,10],"label":"bus"}]
    g=[{"box":[0,0,10,10],"label":"car"}]
    assert recall_for(p,g,.5)==(0.0,0,1)

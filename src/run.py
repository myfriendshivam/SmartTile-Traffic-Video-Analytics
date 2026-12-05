import argparse
from src.evaluator import run

def parser():
    p=argparse.ArgumentParser(description="Evaluate SmartTile baselines")
    p.add_argument("--video",required=True)
    p.add_argument("--annotations",default=None)
    p.add_argument("--model",default="yolo11n.pt")
    p.add_argument("--confidence",type=float,default=.25)
    p.add_argument("--device",default=None)
    p.add_argument("--rows",type=int,default=4); p.add_argument("--cols",type=int,default=4)
    p.add_argument("--top-k",type=int,default=6)
    p.add_argument("--tile-margin",type=int,default=24)
    p.add_argument("--pixel-threshold",type=int,default=25)
    p.add_argument("--iou-threshold",type=float,default=.5)
    p.add_argument("--max-frames",type=int,default=150,help="0 means all frames")
    p.add_argument("--output-dir",default="results/")
    return p

if __name__=="__main__":
    args=parser().parse_args()
    if min(args.rows,args.cols,args.top_k)<1: raise SystemExit("rows, cols, top-k must be positive")
    if not 0<args.iou_threshold<=1: raise SystemExit("IoU threshold must be in (0,1]")
    run(args)

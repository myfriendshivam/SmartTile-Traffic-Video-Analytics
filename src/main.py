import argparse
from pathlib import Path
import cv2
from src.video_loader import VideoLoader
from src.tile_generator import TileGenerator
from src.motion_analyzer import MotionAnalyzer
from src.roi_selector import ROISelector

def visualize_selection(frame, tiles, scores, selected_ids):
    output = frame.copy()
    selected_ids = set(selected_ids)
    for tile in tiles:
        tid = int(tile["tile_id"])
        x1,y1,x2,y2 = tile["x1"],tile["y1"],tile["x2"],tile["y2"]
        color = (0,200,0) if tid in selected_ids else (0,0,255)
        cv2.rectangle(output,(x1,y1),(x2-1,y2-1),color,3)
        cv2.putText(output,f"T{tid}: {scores.get(tid,0.0):.3f}",(x1+8,y1+24),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,color,2,cv2.LINE_AA)
    return output

def main():
    parser=argparse.ArgumentParser(description="SmartTile Day 2: motion-based ROI selection")
    parser.add_argument("--video",default="data/input/traffic.mp4")
    parser.add_argument("--interval",type=int,default=15)
    parser.add_argument("--max-frames",type=int,default=20)
    parser.add_argument("--rows",type=int,default=4)
    parser.add_argument("--cols",type=int,default=4)
    parser.add_argument("--top-k",type=int,default=6)
    parser.add_argument("--pixel-threshold",type=int,default=25)
    parser.add_argument("--frame-dir",default="data/frames")
    parser.add_argument("--output-dir",default="results/frames")
    args=parser.parse_args()
    if args.top_k < 1 or args.top_k > args.rows*args.cols:
        parser.error("--top-k must be between 1 and rows * cols")
    frame_dir, output_dir = Path(args.frame_dir), Path(args.output_dir)
    frame_dir.mkdir(parents=True,exist_ok=True); output_dir.mkdir(parents=True,exist_ok=True)

    print("\n========== SMARTTILE ==========\nDAY 2: MOTION ANALYSIS AND ADAPTIVE ROI SELECTION\n")
    with VideoLoader(args.video) as loader:
        for key,value in loader.get_metadata().items(): print(f"{key}: {value}")
        extracted=loader.extract_frames(frame_dir,args.interval,args.max_frames)
    print(f"\nFrames extracted: {extracted}")

    paths=sorted(frame_dir.glob("*.jpg"))
    if not paths: raise RuntimeError("No frames found. Check input video.")
    generator=TileGenerator(args.rows,args.cols)
    analyzer=MotionAnalyzer(pixel_threshold=args.pixel_threshold)
    selector=ROISelector(top_k=args.top_k)
    previous=None
    total=args.rows*args.cols

    for path in paths:
        frame=cv2.imread(str(path))
        if frame is None:
            print(f"Skipping unreadable image: {path}"); continue
        tiles=generator.generate_tiles(frame)
        if previous is None:
            scores={t["tile_id"]:0.0 for t in tiles}
            selected,rejected,_=selector.select_all(tiles)
            mode="BOOTSTRAP"
        else:
            scores=analyzer.calculate_scores(previous,frame,tiles)
            selected,rejected,_=selector.select(tiles,scores)
            mode="ADAPTIVE"
        selected_ids=[t["tile_id"] for t in selected]
        visual=visualize_selection(frame,tiles,scores,selected_ids)
        out=output_dir/f"{path.stem}_roi.jpg"
        if not cv2.imwrite(str(out),visual): raise IOError(f"Could not save {out}")
        chosen=[round(scores[i],4) for i in selected_ids]
        print(f"{path.name}: mode={mode}, selected={len(selected)}/{total}, "
              f"rejected={len(rejected)}, selected_ids={selected_ids}, scores={chosen}")
        previous=frame
    print(f"\nDay 2 completed. Visualizations: {output_dir}")
    print("Green = selected; red = rejected.")

if __name__=="__main__":
    main()

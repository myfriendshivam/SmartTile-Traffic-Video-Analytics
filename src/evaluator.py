import csv, time
from pathlib import Path
import cv2
import numpy as np


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a); bx1, by1, bx2, by2 = map(float, b)
    iw, ih = max(0, min(ax2,bx2)-max(ax1,bx1)), max(0, min(ay2,by2)-max(ay1,by1))
    inter = iw*ih
    union = max(0,ax2-ax1)*max(0,ay2-ay1)+max(0,bx2-bx1)*max(0,by2-by1)-inter
    return inter/union if union else 0.0


def label(d):
    return str(d.get("label", d.get("class_name", d.get("class_id", "unknown")))).lower()


def nms(dets, threshold=.5):
    dets = sorted(dets, key=lambda d: float(d.get("confidence", 0)), reverse=True)
    kept = []
    for d in dets:
        b = d.get("box", d.get("bbox"))
        if b is not None and all(label(d) != label(k) or box_iou(b, k.get("box", k.get("bbox"))) < threshold for k in kept):
            kept.append(d)
    return kept


def load_annotations(path):
    result = {}
    if not path: return result
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"frame_index","x1","y1","x2","y2","class_name"}
        missing = required - set(reader.fieldnames or [])
        if missing: raise ValueError(f"Annotation CSV missing columns: {sorted(missing)}")
        for r in reader:
            result.setdefault(int(r["frame_index"]), []).append({
                "box":[float(r["x1"]),float(r["y1"]),float(r["x2"]),float(r["y2"])],
                "label":r["class_name"].strip().lower()})
    return result


def recall_for(preds, gts, threshold):
    if not gts: return None, 0, 0
    pairs=[]
    for pi,p in enumerate(preds):
        pb=p.get("box",p.get("bbox"))
        if pb is None: continue
        for gi,g in enumerate(gts):
            if label(p)==label(g):
                ov=box_iou(pb,g["box"])
                if ov>=threshold: pairs.append((ov,pi,gi))
    usedp=set(); usedg=set()
    for _,pi,gi in sorted(pairs, reverse=True):
        if pi not in usedp and gi not in usedg: usedp.add(pi); usedg.add(gi)
    return len(usedg)/len(gts),len(usedg),len(gts)


def tile_boxes(w,h,rows,cols):
    return [(round(c*w/cols),round(r*h/rows),round((c+1)*w/cols),round((r+1)*h/rows))
            for r in range(rows) for c in range(cols)]


def uniform_indices(n,k):
    return sorted(set(np.linspace(0,n-1,num=max(1,min(n,k)),dtype=int).tolist()))


def motion_scores(prev,cur,boxes,threshold):
    a=cv2.GaussianBlur(cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY),(5,5),0)
    b=cv2.GaussianBlur(cv2.cvtColor(cur,cv2.COLOR_BGR2GRAY),(5,5),0)
    diff=cv2.absdiff(a,b); scores=[]
    for x1,y1,x2,y2 in boxes:
        crop=diff[y1:y2,x1:x2]
        scores.append(float(np.count_nonzero(crop>threshold)/crop.size) if crop.size else 0.)
    return scores


def detect_tiles(detector,frame,ids,boxes,margin):
    h,w=frame.shape[:2]; preds=[]; pixels=0
    for i in ids:
        x1,y1,x2,y2=boxes[i]
        x1,y1=max(0,x1-margin),max(0,y1-margin)
        x2,y2=min(w,x2+margin),min(h,y2+margin)
        crop=frame[y1:y2,x1:x2]
        if crop.size==0: continue
        pixels += crop.shape[0]*crop.shape[1]
        for raw in detector.detect(crop) or []:
            b=raw.get("box",raw.get("bbox"))
            if b is None: continue
            d=dict(raw); d["box"]=[float(b[0])+x1,float(b[1])+y1,float(b[2])+x1,float(b[3])+y1]
            preds.append(d)
    return nms(preds),pixels


def make_detector(model,confidence,device):
    from src.object_detector import ObjectDetector
    attempts=[
        lambda:ObjectDetector(model_path=model,confidence=confidence,device=device),
        lambda:ObjectDetector(model=model,confidence=confidence,device=device),
        lambda:ObjectDetector(model_path=model,confidence=confidence),
        lambda:ObjectDetector(model=model,confidence=confidence),
        lambda:ObjectDetector(model),lambda:ObjectDetector()]
    error=None
    for fn in attempts:
        try: return fn()
        except TypeError as e: error=e
    raise error


def run(args):
    annotations=load_annotations(args.annotations)
    detector=make_detector(args.model,args.confidence,args.device)
    cap=cv2.VideoCapture(args.video)
    if not cap.isOpened(): raise FileNotFoundError(args.video)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    boxes=tile_boxes(w,h,args.rows,args.cols); n=len(boxes); full_pixels=w*h
    rows=[]; prev=None; frame_idx=0; wall=time.perf_counter()
    while True:
        ok,frame=cap.read()
        if not ok or (args.max_frames and frame_idx>=args.max_frames): break
        methods=[]
        t=time.perf_counter(); p=detector.detect(frame) or []; lat=time.perf_counter()-t
        methods.append(("full_frame",p,full_pixels,lat,n))
        uids=uniform_indices(n,args.top_k)
        t=time.perf_counter(); p,px=detect_tiles(detector,frame,uids,boxes,args.tile_margin); lat=time.perf_counter()-t
        methods.append(("uniform_tiles",p,px,lat,len(uids)))
        if prev is None: aids=list(range(n))
        else:
            scores=motion_scores(prev,frame,boxes,args.pixel_threshold)
            aids=sorted(range(n),key=lambda i:(-scores[i],i))[:max(1,min(n,args.top_k))]
        t=time.perf_counter(); p,px=detect_tiles(detector,frame,aids,boxes,args.tile_margin); lat=time.perf_counter()-t
        methods.append(("adaptive_roi",p,px,lat,len(aids)))
        gt=annotations.get(frame_idx)
        for name,p,px,lat,k in methods:
            rec,matched,total=recall_for(p,gt,args.iou_threshold) if gt is not None else (None,0,0)
            rows.append(dict(frame_index=frame_idx,method=name,selected_tiles=k,processed_pixels=px,
                data_reduction_pct=max(0.,(1-px/full_pixels)*100),latency_ms=lat*1000,
                fps=(1/lat if lat else 0),detections=len(p),ground_truth_objects=total,
                matched_objects=matched,recall=("" if rec is None else rec)))
        prev=frame; frame_idx+=1
    cap.release()
    if not rows: raise RuntimeError("No video frames processed.")
    with (out/"per_frame_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary=[]
    for method in ("full_frame","uniform_tiles","adaptive_roi"):
        rr=[r for r in rows if r["method"]==method]
        total=sum(r["ground_truth_objects"] for r in rr); matched=sum(r["matched_objects"] for r in rr)
        total_latency=sum(r["latency_ms"] for r in rr)
        summary.append(dict(method=method,frames=len(rr),
            avg_data_reduction_pct=float(np.mean([r["data_reduction_pct"] for r in rr])),
            avg_latency_ms=float(np.mean([r["latency_ms"] for r in rr])),
            avg_fps=(len(rr)/(total_latency/1000) if total_latency else 0),
            avg_detections_per_frame=float(np.mean([r["detections"] for r in rr])),
            ground_truth_objects=total,matched_objects=matched,
            ground_truth_recall=(matched/total if total else "")))
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(summary[0])); wr.writeheader(); wr.writerows(summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    charts=[("avg_data_reduction_pct","Data reduction (%)","data_reduction.png"),
            ("avg_latency_ms","Average latency (ms/frame)","latency.png"),
            ("avg_fps","Throughput (FPS)","fps.png"),
            ("ground_truth_recall","Ground-truth recall","recall.png")]
    for key,title,filename in charts:
        vals=[s[key] for s in summary]
        if key=="ground_truth_recall" and all(v=="" for v in vals): continue
        vals=[float(v) if v!="" else 0 for v in vals]
        fig,ax=plt.subplots(figsize=(8,5)); bars=ax.bar([s["method"] for s in summary],vals)
        ax.set_title(title); ax.set_ylabel(title); ax.tick_params(axis="x",rotation=12); ax.grid(axis="y",alpha=.25)
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{v:.3f}",ha="center",va="bottom",fontsize=8)
        fig.tight_layout(); fig.savefig(out/filename,dpi=160); plt.close(fig)
    print(f"Processed {frame_idx} frames in {time.perf_counter()-wall:.2f}s")
    print(f"Results saved in {out}")
    if not annotations: print("No annotations supplied: ground-truth recall is not calculated.")
    return summary

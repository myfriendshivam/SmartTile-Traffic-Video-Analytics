from pathlib import Path
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "results" / "videos"
DAY4_DIR = ROOT / "results" / "day4"

st.set_page_config(page_title="SmartTile Traffic Analytics", page_icon="🚦", layout="wide")
st.title("🚦 SmartTile: Traffic Video Analytics")
st.caption("Bandwidth-efficient traffic video analytics using adaptive region-of-interest selection")

tabs = st.tabs(["Overview", "Video results", "Performance evaluation", "Methodology"])
with tabs[0]:
    st.header("Project overview")
    st.write("SmartTile evaluates whether motion-guided tile selection can reduce detector input pixels while retaining useful traffic-object detections.")
    a,b,c = st.columns(3)
    a.metric("Tile grid", "4 × 4")
    b.metric("Adaptive selection", "Top-K motion tiles")
    c.metric("Detector", "YOLO")
    st.markdown("**Baselines:** full-frame YOLO, uniform tile selection, and motion-adaptive ROI selection.")
with tabs[1]:
    st.header("Detection videos")
    videos = [
        ("Original video", ROOT/"data"/"input"/"traffic.mp4"),
        ("Full-frame YOLO", VIDEO_DIR/"smarttile_full_frame_yolo.mp4"),
        ("Adaptive-tile YOLO", VIDEO_DIR/"smarttile_adaptive_tiles_yolo.mp4"),
    ]
    cols = st.columns(2)
    for i,(label,path) in enumerate(videos):
        with cols[i%2]:
            st.subheader(label)
            if path.exists(): st.video(str(path))
            else: st.warning(f"Missing: {path.relative_to(ROOT)}")
with tabs[2]:
    st.header("Day 4 experimental results")
    summary = DAY4_DIR/"day4_summary.csv"
    if summary.exists():
        df = pd.read_csv(summary)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download summary CSV", df.to_csv(index=False), "day4_summary.csv", "text/csv")
        charts = [
            ("Data reduction", "day4_data_reduction.png"),
            ("Latency", "day4_latency.png"),
            ("FPS", "day4_fps.png"),
            ("Ground-truth recall", "day4_recall.png"),
        ]
        for label,name in charts:
            p = DAY4_DIR/name
            if p.exists():
                st.subheader(label); st.image(str(p), use_container_width=True)
        per_frame = DAY4_DIR/"day4_per_frame_metrics.csv"
        if per_frame.exists():
            with st.expander("Per-frame metrics"):
                detail = pd.read_csv(per_frame)
                st.dataframe(detail, use_container_width=True, hide_index=True)
                st.download_button("Download per-frame CSV", detail.to_csv(index=False), "day4_per_frame_metrics.csv", "text/csv")
        if "ground_truth_recall" not in df.columns or pd.to_numeric(df["ground_truth_recall"], errors="coerce").isna().all():
            st.warning("Ground-truth recall is unavailable. Provide verified annotations and rerun Day 4; detection counts are not recall.")
    else:
        st.warning("Day 4 summary not found. Run the Day 4 evaluator first.")
        st.code("python -m src.run_day4 --video data/input/traffic.mp4 --top-k 6 --max-frames 0")
with tabs[3]:
    st.header("Methodology")
    st.markdown("""
    - Full-frame: YOLO receives the complete frame.
    - Uniform tiles: YOLO receives a fixed, spatially distributed set of tiles.
    - Adaptive ROI: motion scores rank tiles using consecutive-frame differences.
    - Data reduction is calculated from pixels passed to detector inputs.
    - Recall requires manually verified ground-truth bounding-box annotations.
    """)
    st.header("Limitations")
    st.markdown("""
    Motion selection can miss stationary objects. Multiple crop-level model calls can increase latency.
    Results depend on video, model, hardware, confidence threshold, annotations, and timing scope.
    This dashboard displays existing outputs; it does not run YOLO inference itself.
    """)

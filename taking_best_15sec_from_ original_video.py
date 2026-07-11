import os
import cv2
import numpy as np
import insightface
from scipy.spatial.distance import cosine
from tqdm import tqdm
import subprocess
import sys
import onnxruntime
import glob

# ============================================================
# CONFIGURATION - EDIT THESE PATHS AND SETTINGS
# ============================================================
CONFIG = {
    # --- INPUT / OUTPUT PATHS ---
    "input_folder": r"E:\Deepfake Research\automation\AMIO",
    "output_folder": r"E:\Deepfake Research\automation\best 15 sec",

    # --- CLIP SETTINGS ---
    "base_name": "BestClip",
    "clip_duration": 15,

    # --- FACE DETECTION SETTINGS ---
    "similarity_threshold": 0.45,
    "sample_interval": 0.5,          # 0.5 for high accuracy (1.0 is faster but less precise)
    "det_size": (640, 640),

    # --- QUALITY FILTERS ---
    "max_yaw": 35,          # degrees (soft limit, higher yaw gets lower score)
    "min_det_score": 0.6,   # confidence (0-1) - frames below this are ignored
    "min_face_area": 0.008, # 0.8% of frame (very small faces are ignored)

    # --- STRICT 15-SECOND COVERAGE ---
    "min_coverage": 0.75,   # Must have a pure main face in at least 75% of the window (11.25s)

    # --- SINGLE‑FACE ENFORCEMENT ---
    "require_single_face": True,  # If True, frames with >1 face are excluded from window evaluation
}
# ============================================================

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv')

# ------------------------------------------------------------
# BLOCK 1: Initialize Face Analysis Model (GPU)
# ------------------------------------------------------------
def init_face_model():
    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        print("⚠️ WARNING: CUDAExecutionProvider NOT available! Running on CPU (slow).")
    else:
        print("✅ CUDAExecutionProvider detected. Running on GPU.")

    print("🚀 Loading InsightFace model...")
    app = insightface.app.FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=0, det_size=CONFIG["det_size"])
    print("✅ Model loaded successfully.")
    return app

# ------------------------------------------------------------
# BLOCK 2: Scan Video – Extract Per‑Frame Face Data
# ------------------------------------------------------------
def scan_video(app, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"❌ Video not found: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    frame_step = max(1, int(fps * CONFIG["sample_interval"]))

    print(f"📹 Scanning {total_frames} frames (sampling every {CONFIG['sample_interval']}s)...")

    # Dictionary: timestamp -> list of face dicts (each with embedding, yaw, det_score, bbox)
    frames_data = {}
    all_embeddings = []
    h, w = None, None

    for idx in tqdm(range(0, total_frames, frame_step), desc="Extracting faces"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        if h is None:
            h, w = frame.shape[:2]

        timestamp = idx / fps
        try:
            faces = app.get(frame)
            face_list = []
            for face in faces:
                if face.det_score > CONFIG["min_det_score"]:
                    emb = face.normed_embedding
                    all_embeddings.append(emb)
                    face_list.append({
                        'embedding': emb,
                        'yaw': face.pose[0],
                        'det_score': face.det_score,
                        'bbox': face.bbox
                    })
            if face_list:
                frames_data[timestamp] = face_list
        except Exception:
            continue

    cap.release()
    total_area = w * h if h is not None and w is not None else 1
    print(f"✅ Collected {len(frames_data)} frames with at least one face detection.")
    return frames_data, all_embeddings, duration, total_area

# ------------------------------------------------------------
# BLOCK 3: Identify Main Face via Clustering
# ------------------------------------------------------------
def find_main_face_embedding(all_embeddings):
    if not all_embeddings:
        raise RuntimeError("❌ No faces detected in the video.")

    threshold = CONFIG["similarity_threshold"]
    clusters = []
    for emb in all_embeddings:
        best_idx = -1
        best_sim = threshold
        for i, (centroid, count) in enumerate(clusters):
            sim = 1 - cosine(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        if best_idx != -1:
            centroid, count = clusters[best_idx]
            new_centroid = (centroid * count + emb) / (count + 1)
            clusters[best_idx] = (new_centroid, count + 1)
        else:
            clusters.append((emb, 1))

    main_emb, count = max(clusters, key=lambda x: x[1])
    print(f"👤 Main face identified. Detected in {count} out of {len(all_embeddings)} sampled frames.")
    return main_emb

# ------------------------------------------------------------
# BLOCK 4: Compute Face Quality Components (only for pure frames)
# ------------------------------------------------------------
def compute_face_components(embedding, yaw, det_score, face_area, total_area, main_emb):
    """
    Returns a tuple of (is_main, area_ratio, det_score, yaw_score).
    is_main = 0.0 if it's not the main person, else 1.0
    """
    sim = 1 - cosine(embedding, main_emb)
    if sim < CONFIG["similarity_threshold"]:
        return 0.0, 0.0, 0.0, 0.0

    # 1. Face Area (normalized, capped at 0.15)
    min_area = CONFIG["min_face_area"]
    area_ratio = face_area / total_area
    area_score = min(1.0, area_ratio / (min_area * 10))

    # 2. Detection score (clarity)
    det_score = min(1.0, det_score)

    # 3. Yaw (0 = perfect frontal, 1 = beyond limit)
    max_yaw = CONFIG["max_yaw"]
    yaw_score = max(0, 1 - (abs(yaw) / max_yaw))

    return 1.0, area_score, det_score, yaw_score

# ------------------------------------------------------------
# BLOCK 5: Find Best Window (Hierarchical Sorting with Single‑Face Purity)
# ------------------------------------------------------------
def find_best_window_from_data(frames_data, total_area, duration, main_emb):
    clip_duration = CONFIG["clip_duration"]
    step = CONFIG["sample_interval"]
    min_coverage = CONFIG.get("min_coverage", 0.75)
    require_single = CONFIG.get("require_single_face", True)

    if duration < clip_duration:
        return None  # video too short

    # Sort timestamps
    all_times = sorted(frames_data.keys())

    # Pre‑compute which frames are "pure" (exactly one face and it matches main)
    # and store their quality metrics.
    pure_frames = []  # list of (timestamp, area_score, det_score, yaw_score)
    for ts, face_list in frames_data.items():
        # If we require single face, skip frames with !=1 face
        if require_single and len(face_list) != 1:
            continue

        # Take the first (and only) face
        face = face_list[0]
        is_main, area_s, det_s, yaw_s = compute_face_components(
            face['embedding'], face['yaw'], face['det_score'],
            (face['bbox'][2] - face['bbox'][0]) * (face['bbox'][3] - face['bbox'][1]),
            total_area, main_emb
        )
        if is_main == 1.0:
            pure_frames.append((ts, area_s, det_s, yaw_s))

    if not pure_frames:
        return None

    # Convert to numpy for fast slicing
    times = np.array([p[0] for p in pure_frames])
    areas = np.array([p[1] for p in pure_frames])
    dets = np.array([p[2] for p in pure_frames])
    yaws = np.array([p[3] for p in pure_frames])

    expected_frames = int(clip_duration / step) + 1
    candidates = []

    # Slide the window over every possible start time (using pure frame timestamps)
    for i in range(len(times)):
        start_time = times[i]
        end_time = start_time + clip_duration
        if end_time > duration:
            break

        mask = (times >= start_time) & (times <= end_time)
        if not np.any(mask):
            continue

        window_area = areas[mask]
        window_det = dets[mask]
        window_yaw = yaws[mask]

        # Coverage = fraction of expected sample points that are pure
        coverage = len(window_area) / expected_frames

        # Strict filter: must meet minimum coverage
        if coverage < min_coverage:
            continue

        # Averages
        avg_area = np.mean(window_area)
        avg_det = np.mean(window_det)
        avg_yaw = np.mean(window_yaw)

        # Stability metrics (lower std = more stable = better)
        std_area = np.std(window_area)
        std_yaw = np.std(window_yaw)

        candidates.append({
            'start': start_time,
            'coverage': coverage,
            'avg_area': avg_area,
            'avg_det': avg_det,
            'avg_yaw': avg_yaw,
            'std_area': std_area,
            'std_yaw': std_yaw
        })

    if not candidates:
        return None

    # 🏆 HIERARCHICAL SORTING (Most important to least important):
    # 1. Coverage (HIGHEST) – now directly reflects single‑face purity
    # 2. Avg Face Area (HIGHEST)
    # 3. Avg Detection Score (HIGHEST)
    # 4. Avg Yaw Score (HIGHEST)
    # 5. Std Area (LOWEST) - stability
    # 6. Std Yaw (LOWEST) - stability
    candidates.sort(key=lambda x: (
        -x['coverage'],
        -x['avg_area'],
        -x['avg_det'],
        -x['avg_yaw'],
        x['std_area'],
        x['std_yaw']
    ))

    best = candidates[0]
    end_time = best['start'] + clip_duration

    print(f"🏆 Best window: {best['start']:.1f}s -> {end_time:.1f}s")
    print(f"   Purity (coverage): {best['coverage']:.1%}  (only single‑main‑face frames)")
    print(f"   Avg Area: {best['avg_area']:.3f}  |  Avg Clarity: {best['avg_det']:.3f}  |  Avg Frontal: {best['avg_yaw']:.3f}")
    print(f"   Stability (Area σ: {best['std_area']:.3f}, Yaw σ: {best['std_yaw']:.1f}°)")

    return best['start'], end_time

# ------------------------------------------------------------
# BLOCK 6: Export Clip with FFmpeg
# ------------------------------------------------------------
def export_clip(video_path, start_time, end_time, output_path):
    duration = end_time - start_time
    if duration <= 0:
        return False
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_time),
        "-i", video_path,
        "-t", str(duration),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "128k",
        output_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    print("="*60)
    print("🎯 DEEPFAKE-READY CLIP EXTRACTOR (Single‑Face Enforced)")
    print("="*60)

    input_folder = CONFIG["input_folder"]
    output_folder = CONFIG["output_folder"]
    os.makedirs(output_folder, exist_ok=True)

    # Deduplicate video files
    video_files = set()
    for ext in VIDEO_EXTS:
        for pattern in [f"*{ext}", f"*{ext.upper()}"]:
            for f in glob.glob(os.path.join(input_folder, pattern)):
                video_files.add(os.path.normcase(f))

    video_files = sorted(list(video_files))

    if not video_files:
        print(f"❌ No video files found in {input_folder}")
        return

    print(f"📂 Found {len(video_files)} unique video(s)")

    face_app = init_face_model()

    processed_count = 0
    for video_path in video_files:
        print(f"\n📹 Processing: {os.path.basename(video_path)}")
        try:
            # 1. Scan video – get per‑frame face data
            frames_data, all_embeddings, duration, total_area = scan_video(face_app, video_path)

            if not all_embeddings:
                print(f"   ⏭️ No faces found.")
                continue

            # 2. Identify main face
            main_emb = find_main_face_embedding(all_embeddings)

            # 3. Find best window (now enforces single‑face purity)
            window = find_best_window_from_data(frames_data, total_area, duration, main_emb)
            if window is None:
                print(f"   ⏭️ No suitable 15s segment found (low coverage or poor quality).")
                continue

            start, end = window

            # 4. Export
            base = os.path.splitext(os.path.basename(video_path))[0]
            base = "".join(c for c in base if c.isalnum() or c in " _-")
            output_name = f"{CONFIG['base_name']}_{base}.mp4"
            output_path = os.path.join(output_folder, output_name)

            if export_clip(video_path, start, end, output_path):
                print(f"   ✅ Exported: {output_name}")
                processed_count += 1
            else:
                print(f"   ❌ FFmpeg export failed.")

        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue

    print(f"\n🎉 All done! Processed {processed_count} videos. Clips saved to: {output_folder}")
    print(f"   (Skipped videos that were too short or lacked consistent single‑face presence.)")

if __name__ == "__main__":
    main()
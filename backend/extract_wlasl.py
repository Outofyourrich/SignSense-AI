from __future__ import annotations

import json
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

from engine import normalize_landmarks

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "wlasl_raw"
JSON_PATH = RAW_DIR / "WLASL_v0.3.json"
VIDEOS_DIR = RAW_DIR / "videos"
OUT_DIR = BASE_DIR / "data"

SEQ_LEN = 30
FEATURE_DIM = 138
TOP_K_CLASSES = 20


def build_video_index(videos_root: Path) -> dict[str, Path]:
    return {p.stem: p for p in videos_root.rglob("*.mp4")}


def extract_frame_138(hand_res, pose_res) -> np.ndarray:
    left_hand = np.zeros((21, 3), dtype=np.float32)
    right_hand = np.zeros((21, 3), dtype=np.float32)
    upper_body = np.zeros((4, 3), dtype=np.float32)

    if hand_res.multi_hand_landmarks and hand_res.multi_handedness:
        for landmarks, handedness in zip(hand_res.multi_hand_landmarks, hand_res.multi_handedness):
            label = handedness.classification[0].label
            coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark], dtype=np.float32)
            if label == "Left":
                left_hand = coords
            elif label == "Right":
                right_hand = coords

    if pose_res.pose_landmarks:
        lm = pose_res.pose_landmarks.landmark
        upper_body = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in (11, 12, 13, 14)], dtype=np.float32)

    raw_vec = np.concatenate([left_hand.flatten(), right_hand.flatten(), upper_body.flatten()]).astype(np.float32)
    return normalize_landmarks(raw_vec)


def resample_sequence(frames: list[np.ndarray], target_len: int = SEQ_LEN) -> np.ndarray:
    arr = np.array(frames, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    src_idx = np.linspace(0, len(arr) - 1, len(arr))
    dst_idx = np.linspace(0, len(arr) - 1, target_len)
    return np.stack([np.interp(dst_idx, src_idx, arr[:, col]) for col in range(FEATURE_DIM)], axis=1).astype(np.float32)


def extract_video_sequence(video_path: Path, hands, pose) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(extract_frame_138(hands.process(rgb), pose.process(rgb)))
    cap.release()
    return resample_sequence(frames, SEQ_LEN) if frames else None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)

    video_index = build_video_index(VIDEOS_DIR)
    gloss_samples: dict[str, list[Path]] = {}
    for item in entries:
        gloss = item["gloss"]
        for inst in item.get("instances", []):
            vid_id = inst.get("video_id")
            if vid_id in video_index:
                gloss_samples.setdefault(gloss, []).append(video_index[vid_id])

    ranked_glosses = sorted(gloss_samples.keys(), key=lambda g: len(gloss_samples[g]), reverse=True)
    if TOP_K_CLASSES is not None:
        ranked_glosses = ranked_glosses[:TOP_K_CLASSES]

    label_to_idx = {gloss: idx for idx, gloss in enumerate(ranked_glosses)}
    X_list, y_list = [], []

    with mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as hands, mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as pose:
        for i, gloss in enumerate(ranked_glosses, start=1):
            print(f"[{i}/{len(ranked_glosses)}] Extracting '{gloss}' ({len(gloss_samples[gloss])} videos)...")
            for vid_path in gloss_samples[gloss]:
                seq = extract_video_sequence(vid_path, hands, pose)
                if seq is not None:
                    X_list.append(seq)
                    y_list.append(label_to_idx[gloss])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    np.save(OUT_DIR / "X_wlasl.npy", X)
    np.save(OUT_DIR / "y_wlasl.npy", y)
    with open(OUT_DIR / "wlasl_labels.json", "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, indent=2)

    print(f"Done: X={X.shape}, y={y.shape}, classes={len(label_to_idx)}")


if __name__ == "__main__":
    main()

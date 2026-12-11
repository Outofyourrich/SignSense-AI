import numpy as np
from collections import deque
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple


def _generate_synthetic_reference(sign_id: str, frames: int = 30) -> np.ndarray:
    t = np.linspace(0, 1, frames)[:, None]
    rng = np.random.default_rng(abs(hash(sign_id)) % (2**32))
    base = rng.normal(0, 0.15, size=(1, 138))
    motion = np.sin(t * np.pi * (1 + (abs(hash(sign_id)) % 3))) * rng.normal(0.1, 0.22, size=(1, 138))
    return (base + motion).astype(np.float32)


SIGN_CATALOG = {
    "hello": {
        "id": "hello",
        "title": "Hello",
        "difficulty": "Beginner",
        "tip": "Keep shoulders level, raise your signing hand near forehead/temple height, and sweep outward smoothly.",
        "reference": _generate_synthetic_reference("hello"),
    },
    "thank_you": {
        "id": "thank_you",
        "title": "Thank You",
        "difficulty": "Beginner",
        "tip": "Start with flat fingertips near your chin, keep posture upright, and move forward/downward.",
        "reference": _generate_synthetic_reference("thank_you"),
    },
    "please": {
        "id": "please",
        "title": "Please",
        "difficulty": "Beginner",
        "tip": "Keep an open palm on your chest with squared shoulders and trace a smooth circular motion.",
        "reference": _generate_synthetic_reference("please"),
    },
    "help": {
        "id": "help",
        "title": "Help",
        "difficulty": "Intermediate",
        "tip": "Rest a closed thumbs-up fist on your open palm and lift smoothly without hunching shoulders.",
        "reference": _generate_synthetic_reference("help"),
    },
    "learn": {
        "id": "learn",
        "title": "Learn",
        "difficulty": "Intermediate",
        "tip": "Bring pinched fingers from your open palm up toward your forehead with steady elbow support.",
        "reference": _generate_synthetic_reference("learn"),
    },
}


def normalize_landmarks(frame_vec: np.ndarray) -> np.ndarray:
    """
    Centers coordinates around shoulder midpoint and scales by shoulder width.
    Layout (138 floats = 46 points * 3):
      0..20   : Left hand (21 pts)
      21..41  : Right hand (21 pts)
      42..45  : Left shoulder (42), Right shoulder (43), Left elbow (44), Right elbow (45)
    """
    pts = frame_vec.reshape(-1, 3).copy()
    left_shoulder = pts[42]
    right_shoulder = pts[43]

    shoulder_dist = np.linalg.norm(left_shoulder[:2] - right_shoulder[:2])
    if shoulder_dist > 1e-4:
        center = (left_shoulder + right_shoulder) / 2.0
        pts = (pts - center) / shoulder_dist
    return pts.flatten()


def analyze_posture_and_form(seq_raw: np.ndarray, seq_norm: np.ndarray) -> Dict:
    """
    Evaluates real-world posture & movement qualities across the sliding window:
      - Shoulder tilt / slouching
      - Hand height relative to shoulders (ASL signing zone)
      - Hand openness / finger spread
      - Motion speed / smoothness
    Returns scores (0-100), joint color statuses, and specific coaching tips.
    """
    # seq_raw shape: (T, 46, 3) in normalized image coordinates [0..1]
    pts_raw = seq_raw.reshape(len(seq_raw), 46, 3)
    pts_norm = seq_norm.reshape(len(seq_norm), 46, 3)

    l_sh = pts_raw[:, 42, :]
    r_sh = pts_raw[:, 43, :]
    l_el = pts_raw[:, 44, :]
    r_el = pts_raw[:, 45, :]

    # 1. Shoulder alignment (y difference in image coords; smaller is more level)
    shoulder_y_diff = float(np.mean(np.abs(l_sh[:, 1] - r_sh[:, 1])))
    posture_score = float(np.clip(100.0 - (shoulder_y_diff * 450.0), 0.0, 100.0))

    # 2. Signing zone height (in shoulder-normalized coords, negative y is above shoulder midpoint)
    l_hand_pts = pts_norm[:, 0:21, :]
    r_hand_pts = pts_norm[:, 21:42, :]

    l_active = np.linalg.norm(l_hand_pts, axis=(1, 2)).mean() > 0.05
    r_active = np.linalg.norm(r_hand_pts, axis=(1, 2)).mean() > 0.05

    active_ys = []
    if l_active:
        active_ys.append(float(np.mean(l_hand_pts[:, 0, 1])))  # wrist y
    if r_active:
        active_ys.append(float(np.mean(r_hand_pts[:, 0, 1])))

    mean_hand_y = float(np.mean(active_ys)) if active_ys else 0.0
    # Ideal ASL chest-to-forehead zone is roughly y in [-1.1, 0.45] relative to shoulder center
    if mean_hand_y < -1.35:
        zone_penalty = (-1.35 - mean_hand_y) * 55.0
        zone_hint = "Lower your hands slightly—they're above ideal camera/signing height."
    elif mean_hand_y > 0.55:
        zone_penalty = (mean_hand_y - 0.55) * 55.0
        zone_hint = "Raise your hands closer to chest/chin/forehead level for clearer signs."
    else:
        zone_penalty = 0.0
        zone_hint = "Good signing height in front of your upper body."

    zone_score = float(np.clip(100.0 - zone_penalty, 0.0, 100.0))

    # 3. Hand openness / finger extension (mean distance from wrist [0] to fingertips [4, 8, 12, 16, 20])
    tip_indices = [4, 8, 12, 16, 20]
    spreads = []
    if r_active:
        r_wrist = r_hand_pts[:, 0:1, :]
        r_tips = r_hand_pts[:, tip_indices, :]
        spreads.append(float(np.mean(np.linalg.norm(r_tips - r_wrist, axis=2))))
    if l_active:
        l_wrist = l_hand_pts[:, 0:1, :]
        l_tips = l_hand_pts[:, tip_indices, :]
        spreads.append(float(np.mean(np.linalg.norm(l_tips - l_wrist, axis=2))))

    mean_spread = float(np.mean(spreads)) if spreads else 0.0
    handshape_score = float(np.clip(60.0 + min(mean_spread * 45.0, 40.0), 0.0, 100.0)) if (l_active or r_active) else 25.0

    # 4. Motion smoothness (frame-to-frame delta on active hands)
    velocities = []
    if r_active and len(r_hand_pts) > 1:
        velocities.append(np.linalg.norm(np.diff(r_hand_pts[:, 9, :2], axis=0), axis=1).mean())
    if l_active and len(l_hand_pts) > 1:
        velocities.append(np.linalg.norm(np.diff(l_hand_pts[:, 9, :2], axis=0), axis=1).mean())

    avg_vel = float(np.mean(velocities)) if velocities else 0.0
    if avg_vel > 0.14:
        smooth_score = float(np.clip(100.0 - (avg_vel - 0.14) * 260.0, 20.0, 100.0))
        pace_hint = "Slow down your hand motion slightly so transitions stay crisp."
    elif avg_vel < 0.012 and (l_active or r_active):
        smooth_score = 70.0
        pace_hint = "Add a clear sign movement rather than holding completely still."
    else:
        smooth_score = 92.0
        pace_hint = "Steady, controlled signing pace."

    # Build prioritized coaching tips
    tips: List[str] = []
    if posture_score < 72:
        lean_dir = "right" if float(np.mean(l_sh[:, 1] - r_sh[:, 1])) > 0 else "left"
        tips.append(f"Level your shoulders—you are dipping slightly toward your {lean_dir}.")
    if zone_score < 75:
        tips.append(zone_hint)
    if not (l_active or r_active):
        tips.append("Bring at least one hand clearly into view of the webcam.")
    elif handshape_score < 70:
        tips.append("Open or separate your fingers slightly so handshapes read clearly.")
    if smooth_score < 75:
        tips.append(pace_hint)

    if not tips:
        tips.append("Strong posture, signing height, and smooth motion control!")

    # Per-joint status map for UI skeleton coloring ("good" | "warn" | "bad")
    shoulder_status = "good" if posture_score >= 80 else ("warn" if posture_score >= 60 else "bad")
    elbow_status = "good" if zone_score >= 75 else "warn"
    hand_status = "good" if (handshape_score >= 72 and zone_score >= 70) else ("warn" if (l_active or r_active) else "bad")

    joint_colors = {
        "left_hand": hand_status if l_active else "warn",
        "right_hand": hand_status if r_active else "warn",
        "shoulders": shoulder_status,
        "elbows": elbow_status,
    }

    # Ghost hand target (in normalized image coords [0..1]) scaled around shoulder midpoint
    sh_mid_x = float(np.mean((l_sh[:, 0] + r_sh[:, 0]) / 2.0))
    sh_mid_y = float(np.mean((l_sh[:, 1] + r_sh[:, 1]) / 2.0))
    sh_width = max(float(np.mean(np.abs(l_sh[:, 0] - r_sh[:, 0]))), 0.14)

    # Subtle target hand guide box/dots slightly above/front of right shoulder
    ghost_center_x = float(np.clip(sh_mid_x - sh_width * 0.35, 0.15, 0.85))
    ghost_center_y = float(np.clip(sh_mid_y - sh_width * 0.55, 0.15, 0.80))

    return {
        "metrics": {
            "posture": round(posture_score, 1),
            "signing_zone": round(zone_score, 1),
            "hand_clarity": round(handshape_score, 1),
            "smoothness": round(smooth_score, 1),
        },
        "joint_colors": joint_colors,
        "ghost_target": {
            "x": ghost_center_x,
            "y": ghost_center_y,
            "radius": round(sh_width * 0.28, 3),
        },
        "hints": tips[:3],
    }


def compute_dtw_score(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    dist_matrix = cdist(seq_a, seq_b, metric="euclidean")
    n, m = dist_matrix.shape
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = dist_matrix[i - 1, j - 1]
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    path_cost = dp[n, m] / (n + m)
    return float(np.clip(100.0 * np.exp(-0.35 * path_cost), 0.0, 100.0))


class SessionEvaluator:
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.raw_buffer: deque = deque(maxlen=window_size)
        self.norm_buffer: deque = deque(maxlen=window_size)
        self.custom_signs: Dict[str, np.ndarray] = {}

    def reset(self):
        self.raw_buffer.clear()
        self.norm_buffer.clear()

    def push_frame(self, raw_vector: List[float], target_sign: str, mode: str = "practice") -> Dict:
        arr = np.array(raw_vector, dtype=np.float32)
        if arr.shape[0] != 138:
            return {"status": "error", "message": f"Expected 138 features, got {arr.shape[0]}"}

        norm_arr = normalize_landmarks(arr)
        self.raw_buffer.append(arr)
        self.norm_buffer.append(norm_arr)

        if len(self.norm_buffer) < 15:
            return {
                "status": "buffering",
                "frames_collected": len(self.norm_buffer),
                "target_frames": self.window_size,
                "score": 0,
                "hints": ["Position yourself cleanly in frame and begin signing..."],
            }

        seq_raw = np.array(self.raw_buffer, dtype=np.float32)
        seq_norm = np.array(self.norm_buffer, dtype=np.float32)

        ref = self.custom_signs.get(target_sign)
        if ref is None:
            ref = SIGN_CATALOG.get(target_sign, SIGN_CATALOG["hello"])["reference"]

        dtw_score = compute_dtw_score(seq_norm, ref)
        form_analysis = analyze_posture_and_form(seq_raw, seq_norm)
        m = form_analysis["metrics"]

        # Blend trajectory match (55%) with posture, signing zone, hand clarity & smoothness (45%)
        composite_score = round(
            0.55 * dtw_score
            + 0.12 * m["posture"]
            + 0.13 * m["signing_zone"]
            + 0.12 * m["hand_clarity"]
            + 0.08 * m["smoothness"],
            1,
        )

        pass_threshold = 82.0 if mode == "test" else 76.0
        return {
            "status": "evaluated",
            "mode": mode,
            "sign": target_sign,
            "score": composite_score,
            "dtw_score": round(dtw_score, 1),
            "passed": composite_score >= pass_threshold,
            "metrics": m,
            "joint_colors": form_analysis["joint_colors"],
            "ghost_target": form_analysis["ghost_target"],
            "hints": form_analysis["hints"],
        }

    def save_custom_sign(self, name: str, frames: List[List[float]]) -> Dict:
        norm_seq = np.array([normalize_landmarks(np.array(f, dtype=np.float32)) for f in frames])
        sign_id = name.lower().strip().replace(" ", "_")
        self.custom_signs[sign_id] = norm_seq
        return {"id": sign_id, "title": name, "frames_saved": len(norm_seq)}
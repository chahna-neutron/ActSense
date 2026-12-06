from collections import deque
import joblib
import numpy as np
from machine_learning.feature_extraction import (
    NUM_LANDMARKS,
    SEQUENCE_LENGTH,
    VALUES_PER_LANDMARK,
    extract_sequence_features,
)

MODEL_PATH = "machine_learning/models/activity_rf.pkl"


class ActivityPredictor:
    def __init__(self, model_path=MODEL_PATH, smooth_window=5, model=None):
        self.model = model if model is not None else joblib.load(model_path)
        self.frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.prob_buffer = deque(maxlen=smooth_window)
        self.last_probs = {}

    def reset(self):
        self.frame_buffer.clear()
        self.prob_buffer.clear()
        self.last_probs = {}

    def predict_frame(self, landmarks_132):
        """
        Accepts 1 frame of 33 MediaPipe landmarks flattened to 132 values [x, y, z, visibility, ...].
        Combines Random Forest probabilities with biomechanical motion gates and smoothing.
        """
        self.frame_buffer.append(np.asarray(landmarks_132, dtype=np.float32).flatten())

        if len(self.frame_buffer) < SEQUENCE_LENGTH:
            return "Collecting frames...", 0.0

        seq_list = list(self.frame_buffer)
        seq = np.asarray(seq_list, dtype=np.float32).reshape(
            SEQUENCE_LENGTH, NUM_LANDMARKS, VALUES_PER_LANDMARK
        )
        vis = seq[:, :, 3]
        knees_visible = (vis[:, 25].mean() >= 0.45) or (vis[:, 26].mean() >= 0.45)
        ankles_visible = (vis[:, 27].mean() >= 0.45) or (vis[:, 28].mean() >= 0.45)
        lower_body_visible = knees_visible or ankles_visible

        features = extract_sequence_features(seq_list).reshape(1, -1)
        probs = self.model.predict_proba(features)[0].copy()

        # Key biomechanical measurements from the 28-feature vector
        thigh_dy = float(features[0, 0])       # ~0.7-1.0 Standing, <0.5 Sitting
        hip_ang = float(features[0, 3])        # ~165-180 Standing, <135 Sitting
        hip_y_range = float(features[0, 12])   # Vertical hip travel (normalized by torso)
        hip_y_std = float(features[0, 13])     # Vertical hip bounce
        sh_y_range = float(features[0, 15])    # Vertical shoulder travel
        sh_y_std = float(features[0, 16])      # Vertical shoulder bounce
        knee_spd = float(features[0, 20])      # 0.0 if knees not visible
        ankle_spd = float(features[0, 22])     # 0.0 if ankles not visible

        torso_y_range = max(hip_y_range, sh_y_range)
        torso_y_std = max(hip_y_std, sh_y_std)
        leg_spd = max(knee_spd, ankle_spd)

        classes = [str(c).strip().lower() for c in self.model.classes_]

        # 1. Jumping requires real vertical lift of both shoulders and hips
        if sh_y_range < 0.22 or hip_y_range < 0.18:
            for i, cls in enumerate(classes):
                if cls == "jumping":
                    probs[i] *= 0.01

        # 2. Running requires real torso bounce or fast leg speed (never triggers while sitting still)
        if (not lower_body_visible and torso_y_std < 0.05) or (torso_y_std < 0.035 and leg_spd < 0.045):
            for i, cls in enumerate(classes):
                if cls == "running":
                    probs[i] *= 0.01

        # 3. Walking requires leg movement or clear body motion (hand/arm waves won't trigger it)
        if leg_spd < 0.018 and torso_y_range < 0.12:
            for i, cls in enumerate(classes):
                if cls == "walking":
                    probs[i] *= 0.01

        # 4. Stationary posture assist: separate Sitting vs Standing cleanly when knees are visible
        is_stationary = leg_spd < 0.018 and torso_y_range < 0.12 and torso_y_std < 0.035
        if is_stationary and knees_visible:
            if thigh_dy < 0.52 or hip_ang < 140.0:
                for i, cls in enumerate(classes):
                    if cls == "sitting":
                        probs[i] = max(probs[i], 0.05) * 3.0
                    elif cls == "standing":
                        probs[i] *= 0.25
            elif thigh_dy > 0.65 and hip_ang > 152.0:
                for i, cls in enumerate(classes):
                    if cls == "standing":
                        probs[i] = max(probs[i], 0.05) * 3.0
                    elif cls == "sitting":
                        probs[i] *= 0.25

        total = probs.sum()
        if total > 0:
            probs /= total

        self.prob_buffer.append(probs)
        avg_probs = np.mean(self.prob_buffer, axis=0)
        best_idx = int(np.argmax(avg_probs))

        self.last_probs = {
            str(cls): round(float(p), 3)
            for cls, p in zip(self.model.classes_, avg_probs)
        }

        activity = str(self.model.classes_[best_idx])
        confidence = round(float(avg_probs[best_idx]), 2)
        return activity, confidence
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from computer_vision.pose_detection import PoseDetector

ACTIVITIES = ["Standing", "Sitting", "Walking", "Running", "Jumping"]
SEQUENCE_LENGTH = 30
SAMPLES_PER_CLASS = 25  # 25 clips * 5 actions = 125 clean sequences
DATA_PATH = ROOT / "machine_learning" / "data" / "pose_sequences.csv"


def flatten(landmarks):
    return [v for p in landmarks for v in (p["x"], p["y"], p["z"], p["visibility"])]


def main():
    detector = PoseDetector(num_poses=1, enable_hands=False)
    cap = cv2.VideoCapture(0)
    all_rows = []

    print("=== ActSense AI Dataset Recorder (PoseDetector Pipeline) ===")
    print("Click the camera window and press 's' to start each action, or 'q' to quit.")

    try:
        for activity in ACTIVITIES:
            print(f"\nNext activity: {activity.upper()} -> press 's' in camera window")

            # Wait for 's'
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                annotated, _ = detector.process_frame(frame)
                cv2.putText(
                    annotated,
                    f"NEXT: {activity.upper()} | Press 's' to start",
                    (20, annotated.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("ActSense Data Collector", annotated)
                key = cv2.waitKey(10) & 0xFF
                if key == ord("s"):
                    break
                if key == ord("q"):
                    return

            # 3-second countdown so you can step back into position
            end_countdown = time.time() + 3.0
            while time.time() < end_countdown:
                ret, frame = cap.read()
                if not ret:
                    continue
                annotated, _ = detector.process_frame(frame)
                secs = int(end_countdown - time.time()) + 1
                cv2.putText(
                    annotated,
                    f"GET READY ({activity.upper()}): {secs}...",
                    (20, annotated.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 200, 255),
                    2,
                )
                cv2.imshow("ActSense Data Collector", annotated)
                cv2.waitKey(10)

            # Record SAMPLES_PER_CLASS clean sequences (only counting frames where a person is detected)
            sample = 0
            while sample < SAMPLES_PER_CLASS:
                sequence = []
                while len(sequence) < SEQUENCE_LENGTH:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    annotated, data = detector.process_frame(frame)
                    people = data["people"]

                    if people:
                        sequence.append(flatten(people[0]["landmarks"]))
                        msg = f"REC {activity.upper()}: Clip {sample + 1}/{SAMPLES_PER_CLASS} ({len(sequence)}/{SEQUENCE_LENGTH})"
                        color = (0, 0, 255)
                    else:
                        msg = "NO PERSON DETECTED - Step into view!"
                        color = (0, 165, 255)

                    cv2.putText(
                        annotated,
                        msg,
                        (20, annotated.shape[0] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        color,
                        2,
                    )
                    cv2.imshow("ActSense Data Collector", annotated)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        return

                all_rows.append(list(np.asarray(sequence, dtype=np.float32).flatten()) + [activity])
                sample += 1

        if all_rows:
            os.makedirs(DATA_PATH.parent, exist_ok=True)
            df = pd.DataFrame(all_rows)
            df.to_csv(DATA_PATH, index=False)
            print(f"\nSaved {len(df)} sequences to {DATA_PATH}")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
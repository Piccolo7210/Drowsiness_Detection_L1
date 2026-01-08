"""
Eye analysis module for drowsiness detection.
"""

import numpy as np
from collections import deque
from drowsiness.config import config, euclidean_distance, smooth_signal

class EyeAnalyzer:
    def __init__(self):
        self.ear_buffer = deque(maxlen=config.EAR_SMOOTH_FRAMES)
        self.ear_baseline = None
        self.ear_threshold = None
        self.perclos_window = deque(maxlen=config.PERCLOS_WINDOW_SEC * config.FPS)
        self.eyes_closed_start = None
        self.long_closure_detected = False
        self.calibration_ears = []
        self.is_calibrated = False

    def calculate_ear(self, landmarks: np.ndarray) -> float:
        left_vertical_1 = euclidean_distance(landmarks[159], landmarks[145])
        left_vertical_2 = euclidean_distance(landmarks[158], landmarks[153])
        left_horizontal = euclidean_distance(landmarks[33], landmarks[133])
        left_ear = (left_vertical_1 + left_vertical_2) / (2.0 * left_horizontal)
        right_vertical_1 = euclidean_distance(landmarks[386], landmarks[374])
        right_vertical_2 = euclidean_distance(landmarks[385], landmarks[380])
        right_horizontal = euclidean_distance(landmarks[362], landmarks[263])
        right_ear = (right_vertical_1 + right_vertical_2) / (2.0 * right_horizontal)
        return (left_ear + right_ear) / 2.0

    def calibrate(self, ear: float) -> bool:
        if len(self.calibration_ears) < config.CALIBRATION_FRAMES:
            self.calibration_ears.append(ear)
            return False
        if not self.is_calibrated:
            self.ear_baseline = np.mean(self.calibration_ears)
            self.ear_threshold = self.ear_baseline * config.EAR_CLOSED_RATIO
            self.is_calibrated = True
            print(f"✓ Calibration complete: Baseline EAR = {self.ear_baseline:.3f}, Threshold = {self.ear_threshold:.3f}")
        return True

    def analyze(self, landmarks: np.ndarray, timestamp: float) -> dict:
        raw_ear = self.calculate_ear(landmarks)
        if not self.is_calibrated:
            self.calibrate(raw_ear)
            return {
                'ear': raw_ear,
                'is_closed': False,
                'perclos': 0.0,
                'long_closure': False,
                'calibrating': True
            }
        ear = smooth_signal(self.ear_buffer, raw_ear)
        is_closed = ear < self.ear_threshold
        self.perclos_window.append(1 if is_closed else 0)
        perclos = (sum(self.perclos_window) / len(self.perclos_window)) * 100 if self.perclos_window else 0.0
        if is_closed:
            if self.eyes_closed_start is None:
                self.eyes_closed_start = timestamp
            elif timestamp - self.eyes_closed_start >= config.LONG_CLOSURE_SEC:
                self.long_closure_detected = True
        else:
            self.eyes_closed_start = None
            self.long_closure_detected = False
        return {
            'ear': ear,
            'is_closed': is_closed,
            'perclos': perclos,
            'long_closure': self.long_closure_detected,
            'calibrating': False
        }

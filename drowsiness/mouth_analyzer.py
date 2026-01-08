"""
Mouth analysis module for drowsiness detection.
"""

import numpy as np
from collections import deque
from typing import List
from drowsiness.config import config, euclidean_distance, smooth_signal

class MouthAnalyzer:
    def __init__(self):
        self.mar_buffer = deque(maxlen=config.MAR_SMOOTH_FRAMES)
        self.mar_baseline = None
        self.mar_threshold = None
        self.yawn_start_time = None
        self.yawn_history = deque(maxlen=config.YAWN_WINDOW_SEC * config.FPS)
        self.current_yawn_mars = []
        self.yawn_count = 0
        self.calibration_mars = []
        self.is_calibrated = False

    def calculate_mar(self, landmarks: np.ndarray) -> float:
        vertical_1 = euclidean_distance(landmarks[13], landmarks[14])
        vertical_2 = euclidean_distance(landmarks[312], landmarks[311])
        horizontal = euclidean_distance(landmarks[78], landmarks[308])
        mar = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return mar

    def calibrate(self, mar: float) -> bool:
        if len(self.calibration_mars) < config.CALIBRATION_FRAMES:
            self.calibration_mars.append(mar)
            return False
        if not self.is_calibrated:
            self.mar_baseline = np.mean(self.calibration_mars)
            self.mar_threshold = self.mar_baseline * 2.2
            self.is_calibrated = True
            print(f"✓ Calibration complete: Baseline MAR = {self.mar_baseline:.3f}, Threshold = {self.mar_threshold:.3f}")
        return True

    def is_yawn_slow(self, mars: List[float]) -> bool:
        if len(mars) < 5:
            return True
        avg_mar = sum(mars) / len(mars)
        peak_mar = max(mars)
        return avg_mar >= (peak_mar * 0.7)

    def analyze(self, landmarks: np.ndarray, timestamp: float) -> dict:
        raw_mar = self.calculate_mar(landmarks)
        if not self.is_calibrated:
            self.calibrate(raw_mar)
            return {
                'mar': raw_mar,
                'is_yawning': False,
                'yawn_count': 0,
                'yawn_rate': 0.0,
                'calibrating': True
            }
        mar = smooth_signal(self.mar_buffer, raw_mar)
        is_yawning = False
        yawn_detected = False
        if mar > self.mar_threshold:
            if self.yawn_start_time is None:
                self.yawn_start_time = timestamp
                self.current_yawn_mars = [mar]
            else:
                self.current_yawn_mars.append(mar)
                duration = timestamp - self.yawn_start_time
                if config.YAWN_MIN_DURATION <= duration <= config.YAWN_MAX_DURATION:
                    is_yawning = True
        else:
            if self.yawn_start_time is not None:
                duration = timestamp - self.yawn_start_time
                if (duration >= config.YAWN_MIN_DURATION and 
                    len(self.current_yawn_mars) > 0 and
                    self.is_yawn_slow(self.current_yawn_mars)):
                    yawn_detected = True
                    self.yawn_count += 1
                self.yawn_start_time = None
                self.current_yawn_mars = []
        self.yawn_history.append(1 if yawn_detected else 0)
        yawns_in_window = sum(self.yawn_history)
        yawn_rate = yawns_in_window / (config.YAWN_WINDOW_SEC / 60.0)
        return {
            'mar': mar,
            'is_yawning': is_yawning,
            'yawn_count': self.yawn_count,
            'yawn_rate': yawn_rate,
            'calibrating': False
        }

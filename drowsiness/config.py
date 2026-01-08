"""
Configuration, constants, and utility functions for drowsiness detection.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass

@dataclass
class Config:
    FPS: int = 30
    CAMERA_INDEX: int = 0
    EAR_CLOSED_RATIO: float = 0.6
    PERCLOS_WINDOW_SEC: int = 30
    LONG_CLOSURE_SEC: float = 2.0
    MAR_YAWN_THRESHOLD: float = 0.6
    YAWN_MIN_DURATION: float = 0.8
    YAWN_MAX_DURATION: float = 4.0
    YAWN_WINDOW_SEC: int = 60
    PITCH_DROP_THRESHOLD: float = 25.0
    CHIN_DROP_DURATION: float = 2.0
    NOD_WINDOW_SEC: int = 30
    NOD_THRESHOLD: int = 3
    EAR_SMOOTH_FRAMES: int = 5
    MAR_SMOOTH_FRAMES: int = 5
    PITCH_SMOOTH_FRAMES: int = 5
    WEIGHT_PERCLOS: float = 0.4
    WEIGHT_YAWN: float = 0.25
    WEIGHT_CHIN_DROP: float = 0.2
    WEIGHT_NOD: float = 0.15
    DROWSY_THRESHOLD: float = 0.5
    CALIBRATION_FRAMES: int = 150

config = Config()

# Utility functions

def euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    return np.linalg.norm(p1 - p2)

def smooth_signal(buffer: deque, new_value: float) -> float:
    buffer.append(new_value)
    return sum(buffer) / len(buffer)


"""
Head pose analysis module for drowsiness detection.
"""

import cv2
import numpy as np
from collections import deque
from drowsiness.config import config, smooth_signal

POSE_LANDMARKS = {
    'nose_tip': 1,
    'chin': 152,
    'left_eye': 33,
    'right_eye': 263,
    'left_mouth': 61,
    'right_mouth': 291
}

class HeadAnalyzer:
    def __init__(self):
        self.model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ], dtype=np.float64)
        self.camera_matrix = None
        self.dist_coeffs = np.zeros((4, 1))
        self.pitch_buffer = deque(maxlen=config.PITCH_SMOOTH_FRAMES)
        self.pitch_history = deque(maxlen=config.NOD_WINDOW_SEC * config.FPS)
        self.chin_drop_start = None
        self.chin_drop_detected = False
        self.nod_count = 0
        self.last_pitch_direction = None
        self.nod_events = deque(maxlen=config.NOD_WINDOW_SEC * config.FPS)

    def init_camera_matrix(self, frame_width: int, frame_height: int):
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)
        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

    def get_head_pose(self, landmarks: np.ndarray, frame_width: int, frame_height: int):
        if self.camera_matrix is None:
            self.init_camera_matrix(frame_width, frame_height)
        image_points = np.array([
            landmarks[POSE_LANDMARKS['nose_tip']],
            landmarks[POSE_LANDMARKS['chin']],
            landmarks[POSE_LANDMARKS['left_eye']],
            landmarks[POSE_LANDMARKS['right_eye']],
            landmarks[POSE_LANDMARKS['left_mouth']],
            landmarks[POSE_LANDMARKS['right_mouth']]
        ], dtype=np.float64)
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.model_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return 0.0, 0.0, 0.0
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        pose_mat = cv2.hconcat((rotation_mat, translation_vec))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
        pitch = euler_angles[0][0]
        yaw = euler_angles[1][0]
        roll = euler_angles[2][0]
        return pitch, yaw, roll

    def detect_nod(self, pitch: float) -> bool:
        if len(self.pitch_history) < 2:
            return False
        prev_pitch = self.pitch_history[-1]
        pitch_change = pitch - prev_pitch
        if abs(pitch_change) < 2.0:
            return False
        current_direction = 'down' if pitch_change > 0 else 'up'
        nod_detected = False
        if self.last_pitch_direction is not None and current_direction != self.last_pitch_direction:
            nod_detected = True
            self.nod_count += 1
            print(f"  → Nod detected! (pitch: {prev_pitch:.1f}° → {pitch:.1f}°, change: {pitch_change:+.1f}°)")
        self.last_pitch_direction = current_direction
        return nod_detected

    def analyze(self, landmarks: np.ndarray, frame_width: int, frame_height: int, timestamp: float) -> dict:
        pitch, yaw, roll = self.get_head_pose(landmarks, frame_width, frame_height)
        smoothed_pitch = smooth_signal(self.pitch_buffer, pitch)
        self.pitch_history.append(smoothed_pitch)
        normalized_pitch = smoothed_pitch
        if normalized_pitch > 180:
            normalized_pitch -= 360
        elif normalized_pitch < -180:
            normalized_pitch += 360
        is_chin_dropped = normalized_pitch > config.PITCH_DROP_THRESHOLD and normalized_pitch < 90
        if is_chin_dropped:
            if self.chin_drop_start is None:
                self.chin_drop_start = timestamp
            elif timestamp - self.chin_drop_start >= config.CHIN_DROP_DURATION:
                self.chin_drop_detected = True
        else:
            self.chin_drop_start = None
            self.chin_drop_detected = False
        nod_detected = self.detect_nod(smoothed_pitch)
        self.nod_events.append(1 if nod_detected else 0)
        nods_in_window = sum(self.nod_events)
        return {
            'pitch': normalized_pitch,
            'yaw': yaw,
            'roll': roll,
            'chin_dropped': self.chin_drop_detected,
            'nod_detected': nod_detected,
            'nod_count': nods_in_window,
            'nod_rate': nods_in_window / (config.NOD_WINDOW_SEC / 60.0)
        }

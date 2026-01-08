"""
Fusion engine for drowsiness detection.
"""

from collections import deque
from drowsiness.config import config

class FusionEngine:
    def __init__(self):
        self.drowsy_history = deque(maxlen=config.FPS * 5)

    def calculate_weighted_score(self, eye_data: dict, mouth_data: dict, head_data: dict) -> float:
        perclos_norm = min(eye_data['perclos'] / 50.0, 1.0)
        yawn_norm = min(mouth_data['yawn_rate'] / 5.0, 1.0)
        chin_drop_norm = 1.0 if head_data['chin_dropped'] else 0.0
        nod_norm = min(head_data['nod_rate'] / 10.0, 1.0)
        score = (config.WEIGHT_PERCLOS * perclos_norm +
                config.WEIGHT_YAWN * yawn_norm +
                config.WEIGHT_CHIN_DROP * chin_drop_norm +
                config.WEIGHT_NOD * nod_norm)
        return score

    def decide(self, eye_data: dict, mouth_data: dict, head_data: dict) -> dict:
        score = self.calculate_weighted_score(eye_data, mouth_data, head_data)
        is_drowsy = score >= config.DROWSY_THRESHOLD
        reasons = []
        if eye_data['perclos'] > 20:
            reasons.append(f"High PERCLOS: {eye_data['perclos']:.1f}%")
        if eye_data['long_closure']:
            reasons.append("Long eye closure detected")
        if mouth_data['yawn_rate'] > 2:
            reasons.append(f"Frequent yawning: {mouth_data['yawn_rate']:.1f}/min")
        if head_data['chin_dropped']:
            reasons.append(f"Chin dropped (pitch: {head_data['pitch']:.1f}°)")
        if head_data['nod_count'] >= config.NOD_THRESHOLD:
            reasons.append(f"Nodding detected: {head_data['nod_count']} times")
        self.drowsy_history.append(1 if is_drowsy else 0)
        return {
            'is_drowsy': is_drowsy,
            'score': score,
            'reasons': reasons,
            'confidence': sum(self.drowsy_history) / len(self.drowsy_history) if self.drowsy_history else 0.0
        }

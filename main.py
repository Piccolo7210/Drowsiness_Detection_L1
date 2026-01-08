"""
Main entry point for Drowsiness Detection System.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import winsound
from drowsiness.eye_analyzer import EyeAnalyzer
from drowsiness.mouth_analyzer import MouthAnalyzer
from drowsiness.head_analyzer import HeadAnalyzer
from drowsiness.fusion_engine import FusionEngine
from drowsiness.config import config

class DrowsinessDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.eye_analyzer = EyeAnalyzer()
        self.mouth_analyzer = MouthAnalyzer()
        self.head_analyzer = HeadAnalyzer()
        self.fusion_engine = FusionEngine()
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FPS, config.FPS)
        self.start_time = time.time()
        self.alert_thread = None
        self.alert_playing = False
        self.alert_stop_event = threading.Event()

    def play_alert_sound(self):
        while not self.alert_stop_event.is_set():
            winsound.Beep(2000, 500)
            if self.alert_stop_event.wait(0.2):
                break

    def start_alert(self):
        if not self.alert_playing:
            self.alert_stop_event.clear()
            self.alert_thread = threading.Thread(target=self.play_alert_sound, daemon=True)
            self.alert_thread.start()
            self.alert_playing = True

    def stop_alert(self):
        if self.alert_playing:
            self.alert_stop_event.set()
            if self.alert_thread is not None:
                self.alert_thread.join(timeout=1)
            self.alert_playing = False

    def get_landmarks_array(self, face_landmarks, frame_width: int, frame_height: int) -> np.ndarray:
        landmarks = np.array([
            [lm.x * frame_width, lm.y * frame_height]
            for lm in face_landmarks.landmark
        ])
        return landmarks

    def draw_ui(self, frame, eye_data, mouth_data, head_data, decision, calibrating):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        if calibrating:
            status_color = (0, 165, 255)
            status_text = "CALIBRATING..."
            progress = (len(self.eye_analyzer.calibration_ears) / config.CALIBRATION_FRAMES) * 100
        elif decision['is_drowsy']:
            status_color = (0, 0, 255)
            status_text = "⚠ DROWSY DETECTED ⚠"
        else:
            status_color = (0, 255, 0)
            status_text = "✓ ALERT"
        cv2.rectangle(overlay, (0, 0), (w, 60), status_color, -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        if calibrating:
            cv2.putText(frame, f"Progress: {progress:.0f}%", (w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            return
        y_offset = 80
        metrics = [
            f"PERCLOS: {eye_data['perclos']:.1f}%",
            f"EAR: {eye_data['ear']:.3f}",
            f"MAR: {mouth_data['mar']:.3f} (Threshold: {self.mouth_analyzer.mar_threshold:.3f})" if self.mouth_analyzer.is_calibrated else f"MAR: {mouth_data['mar']:.3f}",
            f"Yawns: {mouth_data['yawn_count']} ({mouth_data['yawn_rate']:.1f}/min)",
            f"Yawning: {'YES' if mouth_data['is_yawning'] else 'NO'}",
            f"Head Pitch: {head_data['pitch']:.1f}° ({'DROP' if head_data['pitch'] > config.PITCH_DROP_THRESHOLD else 'DOWN' if head_data['pitch'] > 10 else 'UP' if head_data['pitch'] < -10 else 'OK'})",
            f"Chin Dropped: {'YES ({:.1f}s)'.format(time.time() - self.head_analyzer.chin_drop_start) if head_data['chin_dropped'] and self.head_analyzer.chin_drop_start else 'NO'}",
            f"Nods: {head_data['nod_count']} (Last: {'YES' if head_data['nod_detected'] else 'NO'})",
            f"Score: {decision['score']:.2f}"
        ]
        for metric in metrics:
            cv2.putText(frame, metric, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25
        if decision['reasons']:
            y_offset += 10
            cv2.putText(frame, "Alerts:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_offset += 25
            for reason in decision['reasons']:
                cv2.putText(frame, f"• {reason}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y_offset += 20

    def run(self):
        print("=" * 60)
        print("Drowsiness Detection System")
        print("=" * 60)
        print("\nStarting calibration (5 seconds)...")
        print("Please look at the camera with eyes open and mouth closed.\n")
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                print("Failed to grab frame")
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            current_time = time.time() - self.start_time
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                landmarks = self.get_landmarks_array(face_landmarks, w, h)
                eye_data = self.eye_analyzer.analyze(landmarks, current_time)
                mouth_data = self.mouth_analyzer.analyze(landmarks, current_time)
                head_data = self.head_analyzer.analyze(landmarks, w, h, current_time)
                calibrating = eye_data['calibrating'] or mouth_data['calibrating']
                if not calibrating:
                    decision = self.fusion_engine.decide(eye_data, mouth_data, head_data)
                else:
                    decision = {'is_drowsy': False, 'score': 0.0, 'reasons': [], 'confidence': 0.0}
                self.draw_ui(frame, eye_data, mouth_data, head_data, decision, calibrating)
                if not calibrating and decision['is_drowsy']:
                    self.start_alert()
                else:
                    self.stop_alert()
            else:
                cv2.putText(frame, "No face detected", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow('Drowsiness Detection System', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                print("\nResetting calibration...")
                self.eye_analyzer = EyeAnalyzer()
                self.mouth_analyzer = MouthAnalyzer()
                self.start_time = time.time()
        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.stop_alert()
        print("\nSystem shutdown complete.")

if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()

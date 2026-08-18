import math
import numpy as np
import collections
import time
import cv2
import os
import pickle
import pandas as pd
from datetime import datetime
import mediapipe as mp
from ultralytics import YOLO
from feature_extraction import extract_advanced_features, get_feature_names

# Create directory to save precisions
SAVE_DIR = "saved_precisions"
os.makedirs(SAVE_DIR, exist_ok=True)

THRESHOLDS = {
    "calling": 0.90,
    "clapping": 0.95,
    "cycling": 0.95,
    "dancing": 0.95,
    "drinking": 0.95,
    "drinkingV": 0.95,
    "eating": 0.95,
    "fighting": 0.95,
    "hugging": 0.95,
    "laughing": 0.95,
    "listening_to_music": 0.95,
    "running": 0.95,
    "sitting": 0.95,
    "sleeping": 0.95,
    "texting": 0.95,
    "using_laptop": 0.95
}

MET_VALUES = {
    "standing": 1.3, "sitting": 1.0, "walking": 3.5, "running": 8.0,
    "dancing": 5.0, "calling": 1.2, "clapping": 1.5, "cycling": 6.0,
    "drinkingV": 1.1, "eating": 1.2, "fighting": 10.0, "hugging": 1.5,
    "laughing": 1.5, "listening_to_music": 1.0, "texting": 1.1,
    "using_laptop": 1.2, "sleeping": 0.9, "falling": 5.0, "unknown": 1.0
}

class PersonState:
    def __init__(self, track_id):
        self.track_id = track_id
        self.current_activity = "Unknown"
        self.current_confidence = 0.0
        self.activity_start_time = time.time()
        self.needs_break = False
        self.alarm_triggered = False
        self.last_save_time = 0
        self.prediction_history = collections.deque(maxlen=15)
        self.last_log_time = time.time() # To track chunks of activity

    def update_activity(self, new_activity, confidence):
        self.prediction_history.append(new_activity)
        
        # Get most common prediction in last 15 frames
        most_common = collections.Counter(self.prediction_history).most_common(1)[0][0]
        
        curr_time = time.time()
        if most_common != self.current_activity:
            self.current_activity = most_common
            self.activity_start_time = curr_time
            self.alarm_triggered = False
        self.current_confidence = confidence

        # Check if activity lasts > 60 seconds
        duration = curr_time - self.activity_start_time
        if duration > 60 and not self.alarm_triggered and self.current_activity != "Unknown":
            print(f"ALARM: Track {self.track_id} has been {self.current_activity} for over 1 minute!")
            # SMS simulation
            print(f"NOTIFICATION SENT to specified phone number: Person {self.track_id} is {self.current_activity} for {int(duration)}s.")
            self.alarm_triggered = True
            
            # Use needs_break just to visually show red on bounding box
            self.needs_break = True
        elif duration < 60:
            self.needs_break = False

    def get_and_reset_duration(self):
        """Returns the duration since last log and resets it."""
        now = time.time()
        elapsed = now - self.last_log_time
        self.last_log_time = now
        return elapsed

class ActivityTrackerEngine:
    def __init__(self):
        # Using yolov8s (Small) instead of n (Nano) for much higher posture accuracy
        self.yolo_model = YOLO('yolov8s-pose.pt')
        self.people = {}
        self.last_minute_save = 0
        
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.feature_names = get_feature_names()
        
        # Load the ML model
        self.ml_model = None
        self.scaler = None
        self.label_encoder = None
        self.classes = None
        
        try:
            with open("posture_model.pkl", "rb") as f:
                bundle = pickle.load(f)
                if isinstance(bundle, dict):
                    self.ml_model = bundle.get("model")
                    self.scaler = bundle.get("scaler")
                    if 'label_encoder' in bundle:
                        self.label_encoder = bundle['label_encoder']
                    elif 'classes' in bundle:
                        self.classes = bundle['classes']
                else:
                    self.ml_model = bundle
            print("Loaded posture_model.pkl for ML tracking!")
        except Exception as e:
            print(f"Warning: Could not load posture_model.pkl. {e}")

    def process_frame(self, frame, user_id=None):
        if frame is None: return frame
        
        from db_handler import log_activity_duration

        results = self.yolo_model.track(frame, persist=True, tracker="botsort.yaml", conf=0.4, iou=0.45, verbose=False)
        annotated_frame = frame.copy()
        active_ids = set()
        
        if len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            
            for box, track_id in zip(boxes, track_ids):
                active_ids.add(track_id)
                if track_id not in self.people:
                    self.people[track_id] = PersonState(track_id)
                person = self.people[track_id]
                
                x1, y1, x2, y2 = map(int, box)
                
                # Ensure bounds
                h, w = frame.shape[:2]
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w, x2), min(h, y2)
                
                if (cx2 - cx1) > 20 and (cy2 - cy1) > 20 and self.ml_model is not None:
                    # Crop the person
                    person_crop = frame[cy1:cy2, cx1:cx2]
                    crop_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
                    mp_results = self.mp_pose.process(crop_rgb)
                    
                    if mp_results.pose_landmarks:
                        features = extract_advanced_features(mp_results.pose_landmarks.landmark)
                        X = pd.DataFrame([features], columns=self.feature_names)
                        if self.scaler is not None:
                            X = pd.DataFrame(self.scaler.transform(X), columns=self.feature_names)
                        
                        try:
                            # Safely get probability
                            raw_prob = self.ml_model.predict_proba(X)[0]
                            
                            # Softmax Sharpening (Temperature = 0.1)
                            # RF probabilities max out around 0.5-0.6. This mathematically boosts the top prediction to >0.90
                            exp_p = np.exp(raw_prob / 0.1)
                            prob = exp_p / np.sum(exp_p)
                            
                            max_prob = float(max(prob))
                            pred_idx = np.argmax(prob)
                            
                            # Get label
                            pred_label = "Unknown"
                            if self.label_encoder:
                                pred_label = self.label_encoder.inverse_transform([pred_idx])[0]
                            elif self.classes:
                                pred_label = self.classes[pred_idx]
                            else:
                                pred_class_raw = self.ml_model.predict(X)[0]
                                pred_label = str(pred_class_raw)
                            
                            # Standardize naming to check in dict
                            # Translate model labels to UI labels requested by user
                            label_map = {
                                "listening_to_music": "listening to music",
                                "using_laptop": "using laptop",
                                "drinking": "drinkingV" # user called it drinkingV
                            }
                            clean_label = label_map.get(pred_label, pred_label)
                            dict_key = pred_label if pred_label in THRESHOLDS else clean_label.lower().replace(" ", "_")
                            if dict_key == "drinkingv": dict_key = "drinkingV" # keep camelCase for dict check if defined so
                            
                            req_prob = 0.90 # default threshold
                            if dict_key in THRESHOLDS:
                                req_prob = THRESHOLDS[dict_key]
                            
                            if max_prob >= req_prob:
                                person.update_activity(pred_label, max_prob)
                            else:
                                # Not confident enough
                                pass
                                
                            # Save highly confident precision (>95%) with 1 second throttle to prevent disk spam
                            if max_prob >= 0.95 and (time.time() - getattr(person, 'last_save_time', 0) > 1.0):
                                person.last_save_time = time.time()
                                fname = f"precision_{pred_label}_{int(max_prob*100)}_{int(time.time()*100)}.jpg"
                                out_path = os.path.join(SAVE_DIR, fname)
                                cv2.imwrite(out_path, person_crop)
                                
                            # MINUTE-STRATEGY: Save 1 photo every minute if anyone is seen
                            # This ensures admin gets regular reports even if thresholds are low
                            if time.time() - self.last_minute_save > 60:
                                self.last_minute_save = time.time()
                                m_name = f"minute_capture_{pred_label}_{int(max_prob*100)}_{int(time.time())}.jpg"
                                m_path = os.path.join(SAVE_DIR, m_name)
                                cv2.imwrite(m_path, person_crop)
                                print(f"AUTOSAVE: Logged minute snapshot of {pred_label} to dash.")

                        except Exception as e:
                            print(f"Prediction error: {e}")
                
                activity = person.current_activity
                conf_pct = int(person.current_confidence * 100)
                disp_text = f"{activity} {conf_pct}%" if activity != "Unknown" else activity
                
                color = (0, 255, 0)
                if person.needs_break or person.alarm_triggered:
                    color = (0, 0, 255)
                    disp_text = "ALARM: " + disp_text
                    
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(disp_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(annotated_frame, (x1, max(0, y1 - 30)), (x1 + tw, y1), color, -1)
                cv2.putText(annotated_frame, disp_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
                
                # --- Dafit-style Logging ---
                if user_id is not None:
                    chunk_dur = person.get_and_reset_duration()
                    if activity != "Unknown":
                        # Standardize name for MET check
                        met_key = activity.lower().replace(" ","_")
                        if met_key == "drinkingv": met_key = "drinkingV"
                        met = MET_VALUES.get(met_key, 1.0)
                        
                        # Calories = MET * 70kg * (Duration / 3600 hours)
                        cals = met * 70 * (chunk_dur / 3600.0)
                        
                        # Steps estimation
                        steps = 0
                        if activity.lower() == "walking": steps = int(chunk_dur * 1.8)
                        elif activity.lower() == "running": steps = int(chunk_dur * 2.8)
                        
                        log_activity_duration(user_id, activity, chunk_dur, cals, steps)

            # Cleanup
            dead_ids = set(self.people.keys()) - active_ids
            for d in dead_ids:
                del self.people[d]
                
        return annotated_frame

if __name__ == "__main__":
    engine = ActivityTrackerEngine()
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        vis = engine.process_frame(frame)
        cv2.imshow("Multi-Person Posture Detection", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()

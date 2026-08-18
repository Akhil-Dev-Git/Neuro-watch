import cv2
import mediapipe as mp
import numpy as np
import pickle
import pandas as pd
import argparse
import os
from collections import deque
from feature_extraction import extract_advanced_features, get_feature_names

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='rf', choices=['rf', 'lstm'],
                        help='Model to use for prediction (rf or lstm)')
    return parser.parse_args()

def predict():
    args = parse_args()
    
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils

    scaler = None
    if args.model == 'rf':
        try:
            with open("posture_model.pkl", "rb") as f:
                bundle = pickle.load(f)
            # Support both old (raw model) and new (dict bundle) formats
            if isinstance(bundle, dict):
                model = bundle["model"]
                scaler = bundle.get("scaler", None)
                model_name = bundle.get("model_name", "Unknown")
                accuracy = bundle.get("accuracy", 0)
                print(f"Loaded model: {model_name} (accuracy: {accuracy*100:.1f}%)")
            else:
                model = bundle
                print("Loaded Random Forest model.")
        except FileNotFoundError:
            print("Error: posture_model.pkl not found. Run train_model.py first.")
            return
    elif args.model == 'lstm':
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        try:
            from tensorflow.keras.models import load_model
            model = load_model("posture_lstm_model.keras")
            with open("label_encoder.pkl", "rb") as f:
                label_encoder = pickle.load(f)
            print("Loaded LSTM model.")
        except ImportError:
            print("Error: TensorFlow not installed. Run 'pip install tensorflow'")
            return
        except FileNotFoundError:
            print("Error: posture_lstm_model.keras or label_encoder.pkl not found. Run train_lstm.py first.")
            return

    cap = cv2.VideoCapture(0)
    
    print("-" * 50)
    print("REAL-TIME POSTURE PREDICTION")
    print(f"Using Model: {args.model.upper()}")
    print("Press 'q' in the video window to quit.")
    print("-" * 50)

    feature_names = get_feature_names()
    
    # Buffers for temporal smoothing and LSTM sequences
    sequence_length = 10
    feature_buffer = deque(maxlen=sequence_length)
    prediction_buffer = deque(maxlen=5) # Buffer for final label smoothing
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        
        status_text = "Waiting for subject..."
        color = (0, 0, 255)
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
            features = extract_advanced_features(results.pose_landmarks.landmark)
            
            pred = None
            conf = 0.0
            
            if args.model == 'rf':
                X = pd.DataFrame([features], columns=feature_names)
                if scaler is not None:
                    X = pd.DataFrame(scaler.transform(X), columns=feature_names)
                pred = model.predict(X)[0]
                # Handle models that don't support predict_proba (e.g. some SVMs)
                if hasattr(model, 'predict_proba'):
                    prob = model.predict_proba(X)[0]
                    conf = max(prob) * 100
                else:
                    conf = 85.0  # default confidence for non-proba models
                # Decode label if it's numeric
                if isinstance(pred, (int, np.integer)):
                    if isinstance(bundle, dict) and 'label_encoder' in bundle:
                        pred = bundle['label_encoder'].inverse_transform([pred])[0]
                    elif isinstance(bundle, dict) and 'classes' in bundle:
                        pred = bundle['classes'][pred]
                
            elif args.model == 'lstm':
                feature_buffer.append(features)
                if len(feature_buffer) == sequence_length:
                    # Shape (1, 10, features)
                    X = np.array([list(feature_buffer)])
                    prob = model.predict(X, verbose=0)[0]
                    pred_idx = np.argmax(prob)
                    pred = label_encoder.inverse_transform([pred_idx])[0]
                    conf = prob[pred_idx] * 100
                else:
                    status_text = "Gathering sequence..."
                    color = (0, 165, 255)
            
            if pred is not None:
                prediction_buffer.append((pred, conf))
                
                # We can implement a simple voting mechanism for the last 5 frames
                recent_preds = [p for p, c in prediction_buffer]
                most_common_pred = max(set(recent_preds), key=recent_preds.count)
                
                # Get the average confidence of the most common prediction
                relevant_confs = [c for p, c in prediction_buffer if p == most_common_pred]
                avg_conf = sum(relevant_confs) / len(relevant_confs)
                
                if avg_conf > 85: # Confidence threshold
                    status_text = f"Activity: {most_common_pred} ({avg_conf:.1f}%)"
                    color = (0, 255, 0) if avg_conf > 95 else (0, 165, 255)
                else:
                    status_text = f"Uncertain ({avg_conf:.1f}%)"
                    color = (0, 165, 255)
        else:
            feature_buffer.clear()
            prediction_buffer.clear()
            
        cv2.rectangle(frame, (0, 0), (600, 60), (0, 0, 0), -1)
        cv2.putText(frame, status_text, (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        
        cv2.imshow("Real-Time Activity Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    predict()

import cv2
import mediapipe as mp
import csv
import os
import numpy as np
from feature_extraction import extract_advanced_features, get_feature_names

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

def collect_data(class_name, num_frames=500):
    cap = cv2.VideoCapture(0)
    
    # Create CSV file if it doesn't exist
    if not os.path.exists("posture_dataset.csv"):
        with open("posture_dataset.csv", mode='w', newline='') as f:
            writer = csv.writer(f)
            headers = ["class"] + get_feature_names()
            writer.writerow(headers)
            
    print(f"Collecting data for class: {class_name}")
    print("Press 'q' to stop early.")
    
    frames_collected = 0
    with open("posture_dataset.csv", mode='a', newline='') as f:
        writer = csv.writer(f)
        
        while cap.isOpened() and frames_collected < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip frame horizontally for a more intuitive selfie-view
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                
                # Extract advanced features
                features = extract_advanced_features(results.pose_landmarks.landmark)
                row = [class_name] + features
                
                writer.writerow(row)
                frames_collected += 1
                
                cv2.putText(frame, f"Class: {class_name} | Collected: {frames_collected}/{num_frames}", 
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Data Collection", frame)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
                
    cap.release()
    cv2.destroyAllWindows()
    print(f"Finished collecting for {class_name}")

if __name__ == "__main__":
    print("-" * 50)
    print("POSTURE DATA COLLECTION MENU")
    print("WARNING: Using new features requires standard format CSV. Delete posture_dataset.csv if from old version.")
    print("-" * 50)
    activity = input("Enter activity name (e.g., sitting, standing, walking): ")
    frames = int(input("Enter number of frames to collect (e.g., 500) [Press enter for default 500]: ") or 500)
    collect_data(activity, frames)

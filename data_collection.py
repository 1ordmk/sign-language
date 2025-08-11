#!/usr/bin/env python3
"""
Data Collection Script for Hand Sign Recognition
Optimized for MacBook Pro M4
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time
from datetime import datetime
import pandas as pd

class HandSignDataCollector:
    def __init__(self, dataset_path="dataset/raw"):
        self.dataset_path = dataset_path
        os.makedirs(dataset_path, exist_ok=True)
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Data storage
        self.landmarks_data = []
        self.current_sign = None
        self.samples_per_sign = 100
        self.collected_samples = 0
        
        # Sign labels (customize based on your needs)
        self.sign_labels = [
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
            "U", "V", "W", "X", "Y", "Z", "SPACE", "DELETE"
        ]
        self.current_sign_index = 0
        
    def extract_landmarks(self, results):
        """Extract hand landmarks as feature vector"""
        if results.multi_hand_landmarks:
            landmarks = []
            for hand_landmarks in results.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
            return np.array(landmarks)
        return None
    
    def normalize_landmarks(self, landmarks):
        """Normalize landmarks relative to wrist position"""
        if landmarks is None or len(landmarks) < 63:  # 21 landmarks * 3 coordinates
            return None
            
        # Reshape to (21, 3)
        landmarks_reshaped = landmarks.reshape(21, 3)
        
        # Get wrist position (landmark 0)
        wrist = landmarks_reshaped[0]
        
        # Normalize relative to wrist
        normalized = landmarks_reshaped - wrist
        
        # Calculate bounding box for scale normalization
        x_coords = normalized[:, 0]
        y_coords = normalized[:, 1]
        
        bbox_width = np.max(x_coords) - np.min(x_coords)
        bbox_height = np.max(y_coords) - np.min(y_coords)
        scale = max(bbox_width, bbox_height)
        
        if scale > 0:
            normalized = normalized / scale
            
        return normalized.flatten()
    
    def collect_data(self):
        """Main data collection loop"""
        # Use AVFoundation backend for M4 Mac
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
            
        print("Hand Sign Data Collection Started")
        print("Instructions:")
        print("- Press SPACE to start collecting for current sign")
        print("- Press 'n' to move to next sign")
        print("- Press 'p' to go to previous sign")
        print("- Press 'q' to quit")
        print("- Press 's' to save current data")
        print(f"\nCurrent sign: {self.sign_labels[self.current_sign_index]}")
        
        collecting = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe
            results = self.hands.process(rgb_frame)
            
            # Draw landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    
                # Collect data if in collection mode
                if collecting:
                    landmarks = self.extract_landmarks(results)
                    normalized_landmarks = self.normalize_landmarks(landmarks)
                    
                    if normalized_landmarks is not None:
                        self.landmarks_data.append({
                            'landmarks': normalized_landmarks.tolist(),
                            'label': self.sign_labels[self.current_sign_index],
                            'timestamp': datetime.now().isoformat()
                        })
                        self.collected_samples += 1
                        
                        if self.collected_samples >= self.samples_per_sign:
                            collecting = False
                            self.collected_samples = 0
                            print(f"Collected {self.samples_per_sign} samples for {self.sign_labels[self.current_sign_index]}")
            
            # Display information on frame
            current_sign = self.sign_labels[self.current_sign_index]
            status = "COLLECTING" if collecting else "READY"
            color = (0, 255, 0) if collecting else (255, 255, 255)
            
            cv2.putText(frame, f"Sign: {current_sign}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Status: {status}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Samples: {self.collected_samples}/{self.samples_per_sign}", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Total: {len(self.landmarks_data)}", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Instructions
            cv2.putText(frame, "SPACE: Start/Stop | N: Next | P: Prev | S: Save | Q: Quit", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Hand Sign Data Collection', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):  # Space bar
                collecting = not collecting
                if collecting:
                    self.collected_samples = 0
                    print(f"Started collecting for: {current_sign}")
                else:
                    print("Collection paused")
            elif key == ord('n'):  # Next sign
                if self.current_sign_index < len(self.sign_labels) - 1:
                    self.current_sign_index += 1
                    collecting = False
                    self.collected_samples = 0
                    print(f"Switched to: {self.sign_labels[self.current_sign_index]}")
            elif key == ord('p'):  # Previous sign
                if self.current_sign_index > 0:
                    self.current_sign_index -= 1
                    collecting = False
                    self.collected_samples = 0
                    print(f"Switched to: {self.sign_labels[self.current_sign_index]}")
            elif key == ord('s'):  # Save data
                self.save_data()
                
        cap.release()
        cv2.destroyAllWindows()
        
        # Save data on exit
        if self.landmarks_data:
            self.save_data()
    
    def save_data(self):
        """Save collected data to files"""
        if not self.landmarks_data:
            print("No data to save")
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save as JSON
        json_path = os.path.join(self.dataset_path, f"landmarks_{timestamp}.json")
        with open(json_path, 'w') as f:
            json.dump(self.landmarks_data, f, indent=2)
        
        # Save as CSV for easy processing
        csv_path = os.path.join(self.dataset_path, f"landmarks_{timestamp}.csv")
        
        # Flatten landmarks for CSV
        csv_data = []
        for sample in self.landmarks_data:
            row = {
                'label': sample['label'],
                'timestamp': sample['timestamp']
            }
            # Add landmark coordinates as separate columns
            landmarks = sample['landmarks']
            for i, coord in enumerate(landmarks):
                row[f'landmark_{i}'] = coord
            csv_data.append(row)
        
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)
        
        print(f"Data saved:")
        print(f"  JSON: {json_path}")
        print(f"  CSV: {csv_path}")
        print(f"  Total samples: {len(self.landmarks_data)}")

def main():
    collector = HandSignDataCollector()
    
    print("Hand Sign Data Collector")
    print("=======================")
    print("Make sure your webcam is connected and working.")
    print("Position your hand clearly in front of the camera.")
    print("Good lighting is essential for accurate detection.")
    print("\nPress Enter to start...")
    input()
    
    try:
        collector.collect_data()
    except KeyboardInterrupt:
        print("\nCollection interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("Data collection finished")

if __name__ == "__main__":
    main()

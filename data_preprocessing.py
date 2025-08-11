#!/usr/bin/env python3
"""
Data Preprocessing for Hand Sign Recognition
Process collected landmark data and prepare for training
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils import shuffle
import glob

class HandSignDataProcessor:
    def __init__(self, raw_data_path="dataset/raw", processed_data_path="dataset/processed"):
        self.raw_data_path = raw_data_path
        self.processed_data_path = processed_data_path
        os.makedirs(processed_data_path, exist_ok=True)
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_all_data(self):
        """Load all collected data from CSV files"""
        csv_files = glob.glob(os.path.join(self.raw_data_path, "landmarks_*.csv"))
        
        if not csv_files:
            print("No CSV files found in raw data directory")
            return None
            
        print(f"Found {len(csv_files)} data files")
        
        all_data = []
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            all_data.append(df)
            print(f"Loaded {len(df)} samples from {os.path.basename(csv_file)}")
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"Total samples loaded: {len(combined_df)}")
        
        return combined_df
    
    def clean_data(self, df):
        """Clean and validate the dataset"""
        print("Cleaning data...")
        
        initial_count = len(df)
        
        # Remove rows with missing landmarks
        landmark_cols = [col for col in df.columns if col.startswith('landmark_')]
        df = df.dropna(subset=landmark_cols)
        
        # Remove rows with invalid landmark values (outside reasonable range)
        for col in landmark_cols:
            df = df[(df[col] >= -2.0) & (df[col] <= 2.0)]
        
        # Remove duplicate samples
        df = df.drop_duplicates(subset=landmark_cols)
        
        final_count = len(df)
        print(f"Cleaned data: {initial_count} -> {final_count} samples")
        
        return df
    
    def extract_features(self, df):
        """Extract and engineer features from landmarks"""
        print("Extracting features...")
        
        landmark_cols = [col for col in df.columns if col.startswith('landmark_')]
        landmarks = df[landmark_cols].values
        
        # Reshape landmarks to (n_samples, 21, 3)
        landmarks_reshaped = landmarks.reshape(-1, 21, 3)
        
        features_list = []
        
        for sample_landmarks in landmarks_reshaped:
            features = self.compute_hand_features(sample_landmarks)
            features_list.append(features)
        
        feature_names = self.get_feature_names()
        features_df = pd.DataFrame(features_list, columns=feature_names)
        
        # Add labels
        features_df['label'] = df['label'].values
        
        print(f"Extracted {len(feature_names)} features per sample")
        return features_df
    
    def compute_hand_features(self, landmarks):
        """Compute meaningful features from hand landmarks"""
        features = []
        
        # 1. Raw normalized coordinates
        features.extend(landmarks.flatten())
        
        # 2. Distances between key landmarks
        # Thumb tip to index tip
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        wrist = landmarks[0]
        
        # Fingertip distances
        features.append(np.linalg.norm(thumb_tip - index_tip))
        features.append(np.linalg.norm(index_tip - middle_tip))
        features.append(np.linalg.norm(middle_tip - ring_tip))
        features.append(np.linalg.norm(ring_tip - pinky_tip))
        
        # Distances from wrist to fingertips
        features.append(np.linalg.norm(thumb_tip - wrist))
        features.append(np.linalg.norm(index_tip - wrist))
        features.append(np.linalg.norm(middle_tip - wrist))
        features.append(np.linalg.norm(ring_tip - wrist))
        features.append(np.linalg.norm(pinky_tip - wrist))
        
        # 3. Angles between fingers
        def angle_between_vectors(v1, v2):
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            return np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        # Finger direction vectors
        thumb_vec = thumb_tip - landmarks[2]
        index_vec = index_tip - landmarks[6]
        middle_vec = middle_tip - landmarks[10]
        ring_vec = ring_tip - landmarks[14]
        pinky_vec = pinky_tip - landmarks[18]
        
        # Angles between adjacent fingers
        features.append(angle_between_vectors(thumb_vec, index_vec))
        features.append(angle_between_vectors(index_vec, middle_vec))
        features.append(angle_between_vectors(middle_vec, ring_vec))
        features.append(angle_between_vectors(ring_vec, pinky_vec))
        
        # 4. Hand orientation and pose features
        # Palm normal vector (cross product of two palm vectors)
        palm_v1 = landmarks[5] - landmarks[17]  # Index base to pinky base
        palm_v2 = landmarks[9] - landmarks[0]   # Middle base to wrist
        palm_normal = np.cross(palm_v1, palm_v2)
        features.extend(palm_normal)
        
        # 5. Finger bend ratios
        def finger_bend_ratio(base, mid, tip):
            d1 = np.linalg.norm(mid - base)
            d2 = np.linalg.norm(tip - mid)
            d_direct = np.linalg.norm(tip - base)
            return (d1 + d2) / (d_direct + 1e-8)
        
        # Finger bend ratios
        features.append(finger_bend_ratio(landmarks[2], landmarks[3], landmarks[4]))   # Thumb
        features.append(finger_bend_ratio(landmarks[5], landmarks[7], landmarks[8]))   # Index
        features.append(finger_bend_ratio(landmarks[9], landmarks[11], landmarks[12])) # Middle
        features.append(finger_bend_ratio(landmarks[13], landmarks[15], landmarks[16])) # Ring
        features.append(finger_bend_ratio(landmarks[17], landmarks[19], landmarks[20])) # Pinky
        
        return features
    
    def get_feature_names(self):
        """Get names for all computed features"""
        names = []
        
        # Raw coordinates
        for i in range(21):
            names.extend([f'landmark_{i}_x', f'landmark_{i}_y', f'landmark_{i}_z'])
        
        # Distance features
        names.extend([
            'thumb_index_dist', 'index_middle_dist', 'middle_ring_dist', 'ring_pinky_dist',
            'wrist_thumb_dist', 'wrist_index_dist', 'wrist_middle_dist', 
            'wrist_ring_dist', 'wrist_pinky_dist'
        ])
        
        # Angle features
        names.extend([
            'thumb_index_angle', 'index_middle_angle', 
            'middle_ring_angle', 'ring_pinky_angle'
        ])
        
        # Palm normal
        names.extend(['palm_normal_x', 'palm_normal_y', 'palm_normal_z'])
        
        # Bend ratios
        names.extend([
            'thumb_bend', 'index_bend', 'middle_bend', 'ring_bend', 'pinky_bend'
        ])
        
        return names
    
    def process_dataset(self, test_size=0.2, validation_size=0.1):
        """Complete data processing pipeline"""
        print("Starting data processing pipeline...")
        
        # Load data
        df = self.load_all_data()
        if df is None:
            return None
        
        # Clean data
        df = self.clean_data(df)
        
        # Extract features
        features_df = self.extract_features(df)
        
        # Shuffle data
        features_df = shuffle(features_df, random_state=42)
        
        # Print class distribution
        print("\nClass distribution:")
        print(features_df['label'].value_counts())
        
        # Separate features and labels
        X = features_df.drop('label', axis=1).values
        y = features_df['label'].values
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_scaled, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        print(f"\nDataset split:")
        print(f"  Training: {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Testing: {len(X_test)} samples")
        
        # Save processed data
        self.save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, features_df)
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'feature_names': self.get_feature_names(),
            'label_encoder': self.label_encoder,
            'scaler': self.scaler
        }
    
    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test, features_df):
        """Save all processed data and metadata"""
        
        # Save numpy arrays
        np.save(os.path.join(self.processed_data_path, 'X_train.npy'), X_train)
        np.save(os.path.join(self.processed_data_path, 'X_val.npy'), X_val)
        np.save(os.path.join(self.processed_data_path, 'X_test.npy'), X_test)
        np.save(os.path.join(self.processed_data_path, 'y_train.npy'), y_train)
        np.save(os.path.join(self.processed_data_path, 'y_val.npy'), y_val)
        np.save(os.path.join(self.processed_data_path, 'y_test.npy'), y_test)
        
        # Save feature dataframe
        features_df.to_csv(os.path.join(self.processed_data_path, 'features.csv'), index=False)
        
        # Save preprocessors
        joblib.dump(self.scaler, os.path.join(self.processed_data_path, 'scaler.pkl'))
        joblib.dump(self.label_encoder, os.path.join(self.processed_data_path, 'label_encoder.pkl'))
        
        # Save metadata
        metadata = {
            'feature_names': self.get_feature_names(),
            'num_features': len(self.get_feature_names()),
            'num_classes': len(self.label_encoder.classes_),
            'class_names': self.label_encoder.classes_.tolist(),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test)
        }
        
        with open(os.path.join(self.processed_data_path, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Processed data saved to: {self.processed_data_path}")

def main():
    processor = HandSignDataProcessor()
    
    print("Hand Sign Data Processor")
    print("========================")
    
    # Check if raw data exists
    if not os.path.exists(processor.raw_data_path):
        print(f"Raw data directory not found: {processor.raw_data_path}")
        print("Please run data collection first")
        return
    
    csv_files = glob.glob(os.path.join(processor.raw_data_path, "landmarks_*.csv"))
    if not csv_files:
        print("No landmark CSV files found")
        print("Please run data collection first")
        return
    
    try:
        result = processor.process_dataset()
        if result:
            print("\nData processing completed successfully!")
            print("Ready for model training")
        else:
            print("Data processing failed")
    except Exception as e:
        print(f"Error during processing: {e}")

if __name__ == "__main__":
    main()

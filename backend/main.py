#!/usr/bin/env python3
"""
FastAPI Backend for Hand Sign Recognition
Optimized for MacBook Pro M4
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import mediapipe as mp
import numpy as np
import joblib
import json
import base64
from io import BytesIO
from PIL import Image
import os
from typing import Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HandSignPredictor:
    def __init__(self, models_path="../models", processed_data_path="../dataset/processed"):
        self.models_path = models_path
        self.processed_data_path = processed_data_path
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Load model and preprocessors
        self.load_model()
        
    def load_model(self):
        """Load trained model and preprocessors"""
        try:
            # Load model
            model_path = os.path.join(self.models_path, 'best_model.pkl')
            self.model = joblib.load(model_path)
            
            # Load preprocessors
            scaler_path = os.path.join(self.processed_data_path, 'scaler.pkl')
            self.scaler = joblib.load(scaler_path)
            
            label_encoder_path = os.path.join(self.processed_data_path, 'label_encoder.pkl')
            self.label_encoder = joblib.load(label_encoder_path)
            
            # Load metadata
            with open(os.path.join(self.models_path, 'model_info.json'), 'r') as f:
                self.model_info = json.load(f)
            
            logger.info("Model loaded successfully")
            logger.info(f"Model type: {self.model_info['model_name']}")
            logger.info(f"Classes: {self.model_info['class_names']}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def extract_landmarks(self, image):
        """Extract hand landmarks from image"""
        try:
            # Convert image to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.hands.process(rgb_image)
            
            if results.multi_hand_landmarks:
                landmarks = []
                for hand_landmarks in results.multi_hand_landmarks:
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                return np.array(landmarks), results
            
            return None, results
            
        except Exception as e:
            logger.error(f"Error extracting landmarks: {e}")
            return None, None
    
    def normalize_landmarks(self, landmarks):
        """Normalize landmarks (same as training preprocessing)"""
        if landmarks is None or len(landmarks) < 63:
            return None
            
        landmarks_reshaped = landmarks.reshape(21, 3)
        wrist = landmarks_reshaped[0]
        normalized = landmarks_reshaped - wrist
        
        x_coords = normalized[:, 0]
        y_coords = normalized[:, 1]
        
        bbox_width = np.max(x_coords) - np.min(x_coords)
        bbox_height = np.max(y_coords) - np.min(y_coords)
        scale = max(bbox_width, bbox_height)
        
        if scale > 0:
            normalized = normalized / scale
            
        return normalized.flatten()
    
    def compute_hand_features(self, landmarks):
        """Compute same features as used in training"""
        features = []
        
        # Raw normalized coordinates
        features.extend(landmarks.flatten())
        
        # Reshape for feature computation
        landmarks_reshaped = landmarks.reshape(21, 3)
        
        # Key landmark positions
        thumb_tip = landmarks_reshaped[4]
        index_tip = landmarks_reshaped[8]
        middle_tip = landmarks_reshaped[12]
        ring_tip = landmarks_reshaped[16]
        pinky_tip = landmarks_reshaped[20]
        wrist = landmarks_reshaped[0]
        
        # Distance features
        features.append(np.linalg.norm(thumb_tip - index_tip))
        features.append(np.linalg.norm(index_tip - middle_tip))
        features.append(np.linalg.norm(middle_tip - ring_tip))
        features.append(np.linalg.norm(ring_tip - pinky_tip))
        
        features.append(np.linalg.norm(thumb_tip - wrist))
        features.append(np.linalg.norm(index_tip - wrist))
        features.append(np.linalg.norm(middle_tip - wrist))
        features.append(np.linalg.norm(ring_tip - wrist))
        features.append(np.linalg.norm(pinky_tip - wrist))
        
        # Angle features
        def angle_between_vectors(v1, v2):
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            return np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        thumb_vec = thumb_tip - landmarks_reshaped[2]
        index_vec = index_tip - landmarks_reshaped[6]
        middle_vec = middle_tip - landmarks_reshaped[10]
        ring_vec = ring_tip - landmarks_reshaped[14]
        pinky_vec = pinky_tip - landmarks_reshaped[18]
        
        features.append(angle_between_vectors(thumb_vec, index_vec))
        features.append(angle_between_vectors(index_vec, middle_vec))
        features.append(angle_between_vectors(middle_vec, ring_vec))
        features.append(angle_between_vectors(ring_vec, pinky_vec))
        
        # Palm normal
        palm_v1 = landmarks_reshaped[5] - landmarks_reshaped[17]
        palm_v2 = landmarks_reshaped[9] - landmarks_reshaped[0]
        palm_normal = np.cross(palm_v1, palm_v2)
        features.extend(palm_normal)
        
        # Bend ratios
        def finger_bend_ratio(base, mid, tip):
            d1 = np.linalg.norm(mid - base)
            d2 = np.linalg.norm(tip - mid)
            d_direct = np.linalg.norm(tip - base)
            return (d1 + d2) / (d_direct + 1e-8)
        
        features.append(finger_bend_ratio(landmarks_reshaped[2], landmarks_reshaped[3], landmarks_reshaped[4]))
        features.append(finger_bend_ratio(landmarks_reshaped[5], landmarks_reshaped[7], landmarks_reshaped[8]))
        features.append(finger_bend_ratio(landmarks_reshaped[9], landmarks_reshaped[11], landmarks_reshaped[12]))
        features.append(finger_bend_ratio(landmarks_reshaped[13], landmarks_reshaped[15], landmarks_reshaped[16]))
        features.append(finger_bend_ratio(landmarks_reshaped[17], landmarks_reshaped[19], landmarks_reshaped[20]))
        
        return np.array(features)
    
    def predict(self, image):
        """Predict hand sign from image"""
        try:
            # Extract landmarks
            landmarks, results = self.extract_landmarks(image)
            
            if landmarks is None:
                return {
                    'prediction': 'No hand detected',
                    'confidence': 0.0,
                    'hand_detected': False
                }
            
            # Normalize landmarks
            normalized_landmarks = self.normalize_landmarks(landmarks)
            if normalized_landmarks is None:
                return {
                    'prediction': 'Invalid landmarks',
                    'confidence': 0.0,
                    'hand_detected': False
                }
            
            # Compute features
            features = self.compute_hand_features(normalized_landmarks.reshape(21, 3))
            
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            
            # Make prediction
            prediction_encoded = self.model.predict(features_scaled)[0]
            prediction_proba = self.model.predict_proba(features_scaled)[0]
            
            # Decode prediction
            prediction = self.label_encoder.inverse_transform([prediction_encoded])[0]
            confidence = float(np.max(prediction_proba))
            
            # Get top 3 predictions
            top_indices = np.argsort(prediction_proba)[-3:][::-1]
            top_predictions = []
            for idx in top_indices:
                class_name = self.label_encoder.inverse_transform([idx])[0]
                prob = float(prediction_proba[idx])
                top_predictions.append({'class': class_name, 'confidence': prob})
            
            return {
                'prediction': prediction,
                'confidence': confidence,
                'hand_detected': True,
                'top_predictions': top_predictions
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'prediction': 'Error',
                'confidence': 0.0,
                'hand_detected': False,
                'error': str(e)
            }

# Initialize FastAPI app
app = FastAPI(title="Hand Sign Recognition API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
try:
    predictor = HandSignPredictor()
    logger.info("Hand sign predictor initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize predictor: {e}")
    predictor = None

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Hand Sign Recognition API", "status": "running"}

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy" if predictor is not None else "unhealthy",
        "model_loaded": predictor is not None,
        "model_info": predictor.model_info if predictor else None
    }

@app.post("/predict")
async def predict_hand_sign(file: UploadFile = File(...)):
    """Predict hand sign from uploaded image"""
    if predictor is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Read image file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Make prediction
        result = predictor.predict(image)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Prediction endpoint error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict_base64")
async def predict_from_base64(data: Dict[str, Any]):
    """Predict hand sign from base64 encoded image"""
    if predictor is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Decode base64 image
        image_data = data.get('image', '')
        if image_data.startswith('data:image'):
            # Remove data URL prefix
            image_data = image_data.split(',')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        # Convert to OpenCV format
        opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Make prediction
        result = predictor.predict(opencv_image)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Base64 prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/classes")
async def get_classes():
    """Get available sign classes"""
    if predictor is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "classes": predictor.model_info['class_names'],
        "num_classes": predictor.model_info['num_classes']
    }

@app.get("/model_info")
async def get_model_info():
    """Get model information"""
    if predictor is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return predictor.model_info

if __name__ == "__main__":
    import uvicorn
    
    # Check if model exists
    if not os.path.exists("../models/best_model.pkl"):
        print("Error: Trained model not found!")
        print("Please run the training pipeline first:")
        print("1. python data_collection.py")
        print("2. python data_preprocessing.py") 
        print("3. python model_training.py")
        exit(1)
    
    print("Starting Hand Sign Recognition API...")
    print("API will be available at: http://localhost:8000")
    print("Documentation at: http://localhost:8000/docs")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

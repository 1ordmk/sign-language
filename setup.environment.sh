#!/bin/bash

# Environment Setup for MacBook Pro M4
echo "Setting up Hand Sign Recognition Environment for M4 Mac..."

# Create project directory
mkdir -p hand_sign_recognition
cd hand_sign_recognition

# Create Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies optimized for ARM64
echo "Installing Python dependencies..."

# Core ML/CV packages
pip install --upgrade pip
pip install opencv-python==4.8.1.*
pip install mediapipe==0.10.7
pip install numpy==1.24.3
pip install scikit-learn==1.3.0
pip install joblib==1.3.2

# Web framework
pip install fastapi==0.104.1
pip install uvicorn[standard]==0.24.0
pip install python-multipart==0.0.6
pip install python-jose[cryptography]==3.3.0

# Data processing
pip install pandas==2.0.3
pip install matplotlib==3.7.2
pip install seaborn==0.12.2

# TensorFlow for M4 (optional, if you want to use neural networks)
pip install tensorflow-macos==2.13.0
pip install tensorflow-metal==1.0.1

# Create project structure
mkdir -p {data_collection,dataset,models,backend,frontend}
mkdir -p dataset/{raw,processed,train,test}

# Create requirements.txt
pip freeze > requirements.txt

echo "Python environment setup complete!"
echo "Next: Set up React frontend"

# Frontend setup
cd frontend
npx create-react-app hand-sign-app --template typescript
cd hand-sign-app

npm install react-webcam axios

echo "Environment setup complete!"
echo "Activate Python environment with: source venv/bin/activate"

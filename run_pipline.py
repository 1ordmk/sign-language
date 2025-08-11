#!/usr/bin/env python3
"""
Complete Pipeline Runner for Hand Sign Recognition
Automated execution of the entire pipeline on M4 Mac
"""

import os
import sys
import subprocess
import time
import json
from pathlib import Path

class PipelineRunner:
    def __init__(self):
        self.project_root = Path.cwd()
        self.steps_completed = []
        
    def log(self, message, level="INFO"):
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] {level}: {message}")
    
    def run_command(self, command, cwd=None, check=True):
        """Run shell command with proper error handling"""
        try:
            result = subprocess.run(
                command, 
                shell=True, 
                cwd=cwd or self.project_root,
                capture_output=True, 
                text=True, 
                check=check
            )
            return result.returncode == 0, result.stdout, result.stderr
        except subprocess.CalledProcessError as e:
            return False, e.stdout, e.stderr
    
    def check_prerequisites(self):
        """Check system prerequisites"""
        self.log("Checking prerequisites...")
        
        # Check Python version
        python_version = sys.version_info
        if python_version.major != 3 or python_version.minor < 9:
            self.log("Python 3.9+ required", "ERROR")
            return False
        
        # Check if on macOS
        if sys.platform != "darwin":
            self.log("This pipeline is optimized for macOS", "WARNING")
        
        # Check camera availability
        try:
            import cv2
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                self.log("Camera not accessible", "ERROR")
                return False
            cap.release()
            self.log("Camera accessible")
        except ImportError:
            self.log("OpenCV not installed", "WARNING")
        
        return True
    
    def setup_environment(self):
        """Set up Python environment and dependencies"""
        self.log("Setting up environment...")
        
        # Check if virtual environment exists
        venv_path = self.project_root / "venv"
        if not venv_path.exists():
            self.log("Creating virtual environment...")
            success, stdout, stderr = self.run_command("python3 -m venv venv")
            if not success:
                self.log(f"Failed to create venv: {stderr}", "ERROR")
                return False
        
        # Install requirements
        self.log("Installing Python dependencies...")
        pip_cmd = "venv/bin/pip install -r requirements.txt"
        success, stdout, stderr = self.run_command(pip_cmd)
        if not success:
            self.log(f"Failed to install dependencies: {stderr}", "ERROR")
            return False
        
        self.log("Environment setup complete")
        return True
    
    def collect_data(self, auto_mode=False):
        """Run data collection"""
        self.log("Starting data collection...")
        
        if auto_mode:
            self.log("Auto mode not implemented for data collection")
            self.log("Please run manually: python data_collection.py")
            return False
        
        # Check if data already exists
        raw_data_path = self.project_root / "dataset" / "raw"
        if raw_data_path.exists() and list(raw_data_path.glob("landmarks_*.csv")):
            use_existing = input("Existing data found. Use existing data? (y/n): ").lower()
            if use_existing == 'y':
                self.log("Using existing data")
                return True
        
        self.log("Starting interactive data collection...")
        self.log("Follow the on-screen instructions")
        
        # Run data collection
        success, stdout, stderr = self.run_command("venv/bin/python data_collection.py")
        if success:
            self.log("Data collection completed")
            return True
        else:
            self.log(f"Data collection failed: {stderr}", "ERROR")
            return False
    
    def preprocess_data(self):
        """Run data preprocessing"""
        self.log("Preprocessing data...")
        
        success, stdout, stderr = self.run_command("venv/bin/python data_preprocessing.py")
        if success:
            self.log("Data preprocessing completed")
            return True
        else:
            self.log(f"Data preprocessing failed: {stderr}", "ERROR")
            return False
    
    def train_model(self):
        """Train the machine learning model"""
        self.log("Training model...")
        
        success, stdout, stderr = self.run_command("venv/bin/python model_training.py")
        if success:
            self.log("Model training completed")
            return True
        else:
            self.log(f"Model training failed: {stderr}", "ERROR")
            return False
    
    def setup_frontend(self):
        """Set up React frontend"""
        self.log("Setting up frontend...")
        
        frontend_path = self.project_root / "frontend" / "hand-sign-app"
        
        # Check if node_modules exists
        if not (frontend_path / "node_modules").exists():
            self.log("Installing npm dependencies...")
            success, stdout, stderr = self.run_command("npm install", cwd=frontend_path)
            if not success:
                self.log(f"npm install failed: {stderr}", "ERROR")
                return False
        
        self.log("Frontend setup complete")
        return True
    
    def test_system(self):
        """Run system integration tests"""
        self.log("Running system tests...")
        
        success, stdout, stderr = self.run_command("venv/bin/python test_system.py")
        if success:
            self.log("System tests passed")
            return True
        else:
            self.log(f"System tests failed: {stderr}", "ERROR")
            return False
    
    def start_services(self):
        """Start backend and frontend services"""
        self.log("Starting services...")
        
        # Start backend
        self.log("Starting FastAPI backend...")
        backend_process = subprocess.Popen([
            "venv/bin/python", "backend/main.py"
        ], cwd=self.project_root)
        
        # Wait for backend to start
        time.sleep(5)
        
        # Test backend health
        try:
            import requests
            response = requests.get("http://localhost:8000/health", timeout=5)
            if response.status_code != 200:
                self.log("Backend health check failed", "ERROR")
                backend_process.terminate()
                return False
        except Exception as e:
            self.log(f"Backend health check failed: {e}", "ERROR")
            backend_process.terminate()
            return False
        
        self.log("Backend started successfully")
        
        # Start frontend
        self.log("Starting React frontend...")
        frontend_path = self.project_root / "frontend" / "hand-sign-app"
        
        try:
            frontend_process = subprocess.Popen([
                "npm", "start"
            ], cwd=frontend_path)
            
            self.log("Frontend starting... (will open in browser)")
            self.log("System is ready!")
            self.log("Backend: http://localhost:8000")
            self.log("Frontend: http://localhost:3000")
            
            # Keep processes running
            try:
                frontend_process.wait()
            except KeyboardInterrupt:
                self.log("Shutting down services...")
                backend_process.terminate()
                frontend_process.terminate()
            
        except Exception as e:
            self.log(f"Frontend start failed: {e}", "ERROR")
            backend_process.terminate()
            return False
        
        return True
    
    def run_complete_pipeline(self, skip_data_collection=False, auto_start=False):
        """Run the complete pipeline"""
        self.log("🚀 Starting Hand Sign Recognition Pipeline")
        self.log("Optimized for MacBook Pro M4")
        print("=" * 60)
        
        steps = [
            ("Prerequisites Check", self.check_prerequisites),
            ("Environment Setup", self.setup_environment),
            ("Frontend Setup", self.setup_frontend),
        ]
        
        if not skip_data_collection:
            steps.append(("Data Collection", lambda: self.collect_data()))
            
        steps.extend([
            ("Data Preprocessing", self.preprocess_data),
            ("Model Training", self.train_model),
            ("System Testing", self.test_system),
        ])
        
        if auto_start:
            steps.append(("Start Services", self.start_services))
        
        # Execute pipeline
        for step_name, step_func in steps:
            self.log(f"Starting: {step_name}")
            
            try:
                success = step_func()
                if success:
                    self.log(f"✅ {step_name} completed")
                    self.steps_completed.append(step_name)
                else:
                    self.log(f"❌ {step_name} failed", "ERROR")
                    self.log_failure_summary()
                    return False
            except Exception as e:
                self.log(f"❌ {step_name} failed with exception: {e}", "ERROR")
                self.log_failure_summary()
                return False
            
            print("-" * 40)
        
        self.log_success_summary()
        return True
    
    def log_failure_summary(self):
        """Log failure summary with next steps"""
        print("\n" + "=" * 60)
        self.log("❌ Pipeline execution failed", "ERROR")
        self.log(f"Completed steps: {', '.join(self.steps_completed)}")
        print("\n🔧 Troubleshooting:")
        print("1. Check the error message above")
        print("2. Ensure all prerequisites are met")
        print("3. Check M4 optimization guide: m4_optimization_guide.md")
        print("4. Run individual scripts manually for debugging")
        print("5. Check camera permissions in System Preferences")
    
    def log_success_summary(self):
        """Log success summary with usage instructions"""
        print("\n" + "=" * 60)
        self.log("🎉 Pipeline execution completed successfully!")
        print("\n🚀 Your Hand Sign Recognition System is ready!")
        print("\nNext Steps:")
        print("1. Backend API: http://localhost:8000")
        print("2. Frontend App: http://localhost:3000")
        print("3. API Docs: http://localhost:8000/docs")
        print("\n📖 Usage:")
        print("- Open the frontend in your browser")
        print("- Click 'Start Recognition'")
        print("- Make hand signs in front of the camera")
        print("- Watch real-time predictions!")
        print("\n🔧 Manual Control:")
        print("- Backend: cd backend && python main.py")
        print("- Frontend: cd frontend/hand-sign-app && npm start")

def main():
    print("🤟 Hand Sign Recognition Pipeline")
    print("Optimized for MacBook Pro M4")
    print("=" * 60)
    
    runner = PipelineRunner()
    
    # Get user preferences
    print("\nPipeline Options:")
    print("1. Full pipeline (collect data + train + deploy)")
    print("2. Skip data collection (use existing data)")
    print("3. Test existing system")
    print("4. Just start services")
    
    choice = input("\nChoose option (1-4): ").strip()
    
    if choice == "1":
        # Full pipeline
        success = runner.run_complete_pipeline(skip_data_collection=False, auto_start=True)
    elif choice == "2":
        # Skip data collection
        success = runner.run_complete_pipeline(skip_data_collection=True, auto_start=True)
    elif choice == "3":
        # Test only
        success = runner.test_system()
        if success:
            start = input("Start services? (y/n): ").lower()
            if start == 'y':
                runner.start_services()
    elif choice == "4":
        # Just start services
        if runner.check_prerequisites():
            success = runner.start_services()
        else:
            success = False
    else:
        print("Invalid choice")
        sys.exit(1)
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()

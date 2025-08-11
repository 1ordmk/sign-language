#!/usr/bin/env python3
"""
Quick Setup Script for Hand Sign Recognition on M4 Mac
Automatically handles the complete setup process
"""

import os
import sys
import subprocess
import time
import json
from pathlib import Path

class QuickSetup:
    def __init__(self):
        self.project_root = Path.cwd()
        
    def log(self, message, level="INFO"):
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] {level}: {message}")
    
    def run_command(self, command, cwd=None, shell=True):
        """Run command with proper error handling"""
        try:
            if shell:
                result = subprocess.run(command, shell=True, cwd=cwd, 
                                      capture_output=True, text=True, check=True)
            else:
                result = subprocess.run(command, cwd=cwd, 
                                      capture_output=True, text=True, check=True)
            return True, result.stdout, result.stderr
        except subprocess.CalledProcessError as e:
            return False, e.stdout, e.stderr
    
    def create_directories(self):
        """Create necessary directory structure"""
        self.log("Creating directory structure...")
        
        directories = [
            "dataset/raw",
            "dataset/processed", 
            "models",
            "backend",
            "frontend"
        ]
        
        for dir_path in directories:
            os.makedirs(dir_path, exist_ok=True)
            self.log(f"Created: {dir_path}")
        
        return True
    
    def create_sample_data(self):
        """Create minimal sample data for testing"""
        self.log("Creating sample training data...")
        
        import pandas as pd
        import numpy as np
        
        # Create sample landmark data
        np.random.seed(42)
        
        # Generate sample data for a few basic signs
        signs = ['A', 'B', 'C', 'HELLO', 'THANKS']
        samples_per_sign = 50
        
        all_data = []
        
        for sign in signs:
            for i in range(samples_per_sign):
                # Generate 21 landmarks * 3 coordinates = 63 features
                landmarks = np.random.randn(63) * 0.1  # Small random values
                
                # Add some pattern for each sign (simplified)
                if sign == 'A':
                    landmarks[12:15] += [0.3, -0.2, 0.1]  # Thumb position
                elif sign == 'B':
                    landmarks[24:27] += [0.1, 0.3, -0.1]  # Index finger
                elif sign == 'C':
                    landmarks[36:39] += [-0.2, 0.2, 0.2]  # Middle finger
                
                row = {'label': sign}
                for j, coord in enumerate(landmarks):
                    row[f'landmark_{j}'] = coord
                
                all_data.append(row)
        
        # Save sample data
        df = pd.DataFrame(all_data)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_path = f"dataset/raw/landmarks_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        
        self.log(f"Sample data created: {csv_path}")
        self.log(f"Total samples: {len(df)} across {len(signs)} classes")
        
        return True
    
    def run_preprocessing(self):
        """Run data preprocessing"""
        self.log("Running data preprocessing...")
        
        success, stdout, stderr = self.run_command("python data_preprocessing.py")
        if success:
            self.log("✅ Data preprocessing completed")
            return True
        else:
            self.log(f"❌ Preprocessing failed: {stderr}", "ERROR")
            return False
    
    def run_training(self):
        """Run model training with minimal hyperparameter tuning"""
        self.log("Running model training...")
        
        # Create a simplified training script call
        success, stdout, stderr = self.run_command("python model_training.py")
        if success:
            self.log("✅ Model training completed")
            return True
        else:
            self.log(f"❌ Training failed: {stderr}", "ERROR")
            return False
    
    def create_backend_structure(self):
        """Create backend directory structure"""
        self.log("Setting up backend structure...")
        
        backend_path = Path("backend")
        backend_path.mkdir(exist_ok=True)
        
        # Copy main.py to backend directory if it doesn't exist
        backend_main = backend_path / "main.py"
        if not backend_main.exists():
            # Copy the main.py content
            import shutil
            if Path("main.py").exists():
                shutil.copy("main.py", backend_main)
                self.log("Copied main.py to backend/")
            else:
                self.log("main.py not found - you'll need to create backend/main.py", "WARNING")
        
        return True
    
    def create_frontend_structure(self):
        """Create React frontend if it doesn't exist"""
        self.log("Setting up frontend structure...")
        
        frontend_path = Path("frontend/hand-sign-app")
        
        if not frontend_path.exists():
            self.log("Creating React app...")
            
            # Create React app
            success, stdout, stderr = self.run_command(
                "npx create-react-app hand-sign-app --template typescript",
                cwd="frontend"
            )
            
            if not success:
                self.log(f"Failed to create React app: {stderr}", "ERROR")
                return False
            
            # Install additional dependencies
            self.log("Installing additional npm packages...")
            success, stdout, stderr = self.run_command(
                "npm install react-webcam axios",
                cwd=frontend_path
            )
            
            if not success:
                self.log(f"Failed to install npm packages: {stderr}", "WARNING")
        
        return True
    
    def quick_setup(self):
        """Run complete quick setup"""
        self.log("🚀 Starting Quick Setup for Hand Sign Recognition")
        self.log("This will create a minimal working system for testing")
        print("="*60)
        
        steps = [
            ("Create Directories", self.create_directories),
            ("Create Sample Data", self.create_sample_data),
            ("Run Preprocessing", self.run_preprocessing),
            ("Run Training", self.run_training),
            ("Setup Backend", self.create_backend_structure),
            ("Setup Frontend", self.create_frontend_structure),
        ]
        
        for step_name, step_func in steps:
            self.log(f"Starting: {step_name}")
            
            try:
                success = step_func()
                if success:
                    self.log(f"✅ {step_name} completed")
                else:
                    self.log(f"❌ {step_name} failed", "ERROR")
                    return False
            except Exception as e:
                self.log(f"❌ {step_name} failed with exception: {e}", "ERROR")
                return False
            
            print("-" * 40)
        
        self.show_next_steps()
        return True
    
    def show_next_steps(self):
        """Show what to do next"""
        print("\n" + "="*60)
        self.log("🎉 Quick setup completed successfully!")
        print("\n🚀 Next Steps:")
        print("1. Start the backend server:")
        print("   cd backend && python main.py")
        print("\n2. In a new terminal, start the frontend:")
        print("   cd frontend/hand-sign-app && npm start")
        print("\n3. Test the system:")
        print("   python test_system.py")
        print("\n📚 For real training data:")
        print("1. Run: python data_collection.py")
        print("2. Collect real hand sign data through the camera interface")
        print("3. Re-run preprocessing and training with your data")
        print("\n🔧 Troubleshooting:")
        print("- Check camera permissions in System Preferences")
        print("- Ensure you're in the project root directory")
        print("- See m4_optimization_guide.md for M4-specific issues")

def main():
    print("🤟 Hand Sign Recognition Quick Setup")
    print("Optimized for MacBook Pro M4")
    print("="*60)
    
    setup = QuickSetup()
    
    # Check if we're in the right directory
    required_files = ['data_collection.py', 'data_preprocessing.py', 'model_training.py']
    missing_files = [f for f in required_files if not Path(f).exists()]
    
    if missing_files:
        print(f"\n❌ Missing required files: {missing_files}")
        print("Please ensure you're in the project root directory with all Python scripts")
        return
    
    print("\nThis script will:")
    print("✅ Create directory structure")
    print("✅ Generate sample training data")
    print("✅ Train a basic model")
    print("✅ Set up backend and frontend")
    print("\n⚠️ Note: This creates a minimal system for testing.")
    print("For best results, collect real data using data_collection.py")
    
    proceed = input("\nProceed with quick setup? (y/n): ").strip().lower()
    if proceed != 'y':
        print("Setup cancelled")
        return
    
    success = setup.quick_setup()
    
    if success:
        print("\n🚀 Quick setup completed! You can now test your system.")
        
        # Ask if user wants to start services immediately
        start_now = input("\nStart backend and frontend now? (y/n): ").strip().lower()
        if start_now == 'y':
            print("\nStarting services...")
            
            # Start backend
            print("Starting backend server...")
            backend_process = subprocess.Popen([
                sys.executable, "backend/main.py"
            ])
            
            time.sleep(3)
            
            # Start frontend
            print("Starting frontend (will open in browser)...")
            try:
                subprocess.run([
                    "npm", "start"
                ], cwd="frontend/hand-sign-app")
            except KeyboardInterrupt:
                print("\nShutting down...")
                backend_process.terminate()
    else:
        print("\n❌ Quick setup failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()

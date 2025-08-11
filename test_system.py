#!/usr/bin/env python3
"""
System Integration Test for Hand Sign Recognition
Test all components on MacBook Pro M4
"""

import cv2
import requests
import base64
import time
import json
import os
import sys
import subprocess
from io import BytesIO
import numpy as np

class SystemTester:
    def __init__(self):
        self.api_url = "http://localhost:8000"
        self.frontend_url = "http://localhost:3000"
        
    def test_camera_access(self):
        """Test camera access with AVFoundation backend"""
        print("Testing camera access...")
        
        try:
            # Test with AVFoundation backend (M4 optimized)
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            
            if not cap.isOpened():
                print("❌ Camera access failed")
                return False
            
            # Test frame capture
            ret, frame = cap.read()
            if not ret:
                print("❌ Frame capture failed")
                cap.release()
                return False
            
            print(f"✅ Camera working: {frame.shape}")
            cap.release()
            return True
            
        except Exception as e:
            print(f"❌ Camera test error: {e}")
            return False
    
    def test_dependencies(self):
        """Test all required dependencies"""
        print("Testing Python dependencies...")
        
        required_packages = [
            'cv2', 'mediapipe', 'numpy', 'sklearn', 
            'fastapi', 'uvicorn', 'joblib', 'pandas'
        ]
        
        failed_imports = []
        
        for package in required_packages:
            try:
                __import__(package)
                print(f"✅ {package}")
            except ImportError as e:
                print(f"❌ {package}: {e}")
                failed_imports.append(package)
        
        if failed_imports:
            print(f"\nMissing packages: {failed_imports}")
            print("Run: pip install -r requirements.txt")
            return False
        
        # Test MediaPipe specifically
        try:
            import mediapipe as mp
            hands = mp.solutions.hands.Hands()
            print("✅ MediaPipe hands initialized")
            hands.close()
        except Exception as e:
            print(f"❌ MediaPipe test failed: {e}")
            return False
        
        return True
    
    def test_model_files(self):
        """Test if trained model files exist"""
        print("Testing model files...")
        
        required_files = [
            "models/best_model.pkl",
            "models/model_info.json",
            "dataset/processed/scaler.pkl",
            "dataset/processed/label_encoder.pkl",
            "dataset/processed/metadata.json"
        ]
        
        missing_files = []
        for file_path in required_files:
            if os.path.exists(file_path):
                print(f"✅ {file_path}")
            else:
                print(f"❌ {file_path}")
                missing_files.append(file_path)
        
        if missing_files:
            print("\nMissing model files. Run the training pipeline:")
            print("1. python data_collection.py")
            print("2. python data_preprocessing.py")
            print("3. python model_training.py")
            return False
        
        return True
    
    def test_api_endpoints(self):
        """Test FastAPI backend endpoints"""
        print("Testing API endpoints...")
        
        # Test health endpoint
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            if response.status_code == 200:
                health_data = response.json()
                print(f"✅ Health check: {health_data['status']}")
                
                if not health_data.get('model_loaded', False):
                    print("❌ Model not loaded in API")
                    return False
            else:
                print(f"❌ Health check failed: {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            print(f"❌ API connection failed: {e}")
            print("Make sure FastAPI server is running:")
            print("cd backend && python main.py")
            return False
        
        # Test classes endpoint
        try:
            response = requests.get(f"{self.api_url}/classes", timeout=5)
            if response.status_code == 200:
                classes_data = response.json()
                print(f"✅ Classes endpoint: {len(classes_data['classes'])} classes")
            else:
                print(f"❌ Classes endpoint failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Classes endpoint error: {e}")
            return False
        
        return True
    
    def test_prediction_pipeline(self):
        """Test end-to-end prediction with camera"""
        print("Testing prediction pipeline...")
        
        if not self.test_camera_access():
            return False
        
        try:
            # Capture a test frame
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                print("❌ Could not capture test frame")
                return False
            
            # Encode frame as base64
            _, buffer = cv2.imencode('.jpg', frame)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send to API
            response = requests.post(
                f"{self.api_url}/predict_base64",
                json={"image": img_base64},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Prediction successful")
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.3f}")
                print(f"   Hand detected: {result['hand_detected']}")
                return True
            else:
                print(f"❌ Prediction failed: {response.status_code}")
                print(f"   Response: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Prediction test error: {e}")
            return False
    
    def test_frontend_connection(self):
        """Test if React frontend is accessible"""
        print("Testing frontend connection...")
        
        try:
            response = requests.get(self.frontend_url, timeout=5)
            if response.status_code == 200:
                print("✅ Frontend accessible")
                return True
            else:
                print(f"❌ Frontend failed: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"❌ Frontend connection failed: {e}")
            print("Make sure React app is running:")
            print("cd frontend/hand-sign-app && npm start")
            return False
    
    def performance_benchmark(self):
        """Run performance benchmark"""
        print("Running performance benchmark...")
        
        if not self.test_camera_access():
            return False
        
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            
            # Warm up
            for _ in range(5):
                ret, frame = cap.read()
                if ret:
                    _, buffer = cv2.imencode('.jpg', frame)
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    requests.post(
                        f"{self.api_url}/predict_base64",
                        json={"image": img_base64},
                        timeout=5
                    )
            
            # Benchmark
            num_tests = 20
            times = []
            successful_predictions = 0
            
            print(f"Running {num_tests} prediction tests...")
            
            for i in range(num_tests):
                start_time = time.time()
                
                ret, frame = cap.read()
                if ret:
                    _, buffer = cv2.imencode('.jpg', frame)
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    response = requests.post(
                        f"{self.api_url}/predict_base64",
                        json={"image": img_base64},
                        timeout=5
                    )
                    
                    end_time = time.time()
                    
                    if response.status_code == 200:
                        successful_predictions += 1
                        times.append(end_time - start_time)
                        print(f"  Test {i+1}: {(end_time - start_time)*1000:.1f}ms")
                
                time.sleep(0.1)  # Small delay between tests
            
            cap.release()
            
            if times:
                avg_time = np.mean(times) * 1000
                min_time = np.min(times) * 1000
                max_time = np.max(times) * 1000
                
                print(f"\n📊 Performance Results:")
                print(f"   Average latency: {avg_time:.1f}ms")
                print(f"   Min latency: {min_time:.1f}ms")
                print(f"   Max latency: {max_time:.1f}ms")
                print(f"   Success rate: {successful_predictions}/{num_tests} ({successful_predictions/num_tests*100:.1f}%)")
                
                # Performance assessment
                if avg_time < 100:
                    print("✅ Excellent performance for real-time use")
                elif avg_time < 200:
                    print("✅ Good performance for real-time use")
                elif avg_time < 500:
                    print("⚠️ Acceptable performance, consider optimization")
                else:
                    print("❌ Poor performance, optimization needed")
                
                return True
            else:
                print("❌ No successful predictions in benchmark")
                return False
                
        except Exception as e:
            print(f"❌ Benchmark error: {e}")
            return False
    
    def run_all_tests(self):
        """Run complete system test suite"""
        print("🧪 Hand Sign Recognition System Test")
        print("="*50)
        
        tests = [
            ("Dependencies", self.test_dependencies),
            ("Model Files", self.test_model_files),
            ("Camera Access", self.test_camera_access),
            ("API Endpoints", self.test_api_endpoints),
            ("Prediction Pipeline", self.test_prediction_pipeline),
            ("Frontend Connection", self.test_frontend_connection),
            ("Performance Benchmark", self.performance_benchmark)
        ]
        
        results = {}
        
        for test_name, test_func in tests:
            print(f"\n🔍 {test_name}")
            print("-" * 30)
            try:
                results[test_name] = test_func()
            except Exception as e:
                print(f"❌ {test_name} failed with exception: {e}")
                results[test_name] = False
            
            time.sleep(1)  # Brief pause between tests
        
        # Summary
        print(f"\n📋 Test Summary")
        print("="*50)
        
        passed = sum(results.values())
        total = len(results)
        
        for test_name, result in results.items():
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"{test_name:.<30} {status}")
        
        print(f"\nOverall: {passed}/{total} tests passed")
        
        if passed == total:
            print("🎉 All tests passed! System is ready for use.")
            print("\nNext steps:")
            print("1. Start backend: cd backend && python main.py")
            print("2. Start frontend: cd frontend/hand-sign-app && npm start")
            print("3. Open browser to http://localhost:3000")
        else:
            print("⚠️ Some tests failed. Please fix issues before proceeding.")
        
        return passed == total

def main():
    print("Hand Sign Recognition System Tester")
    print("Optimized for MacBook Pro M4")
    print()
    
    tester = SystemTester()
    
    # Check if running on macOS
    if sys.platform != "darwin":
        print("⚠️ Warning: This system is optimized for macOS (M4 Mac)")
        print("Some tests may fail on other platforms")
        print()
    
    # Run tests
    success = tester.run_all_tests()
    
    if success:
        print(f"\n🚀 System test completed successfully!")
        
        # Ask if user wants to start services
        start_services = input("\nStart backend and frontend services? (y/n): ").strip().lower()
        if start_services == 'y':
            print("Starting services...")
            
            # Start backend in background
            print("Starting FastAPI backend...")
            backend_process = subprocess.Popen([
                sys.executable, "backend/main.py"
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            time.sleep(3)  # Give backend time to start
            
            # Start frontend
            print("Starting React frontend...")
            try:
                subprocess.run([
                    "npm", "start"
                ], cwd="frontend/hand-sign-app", check=True)
            except subprocess.CalledProcessError as e:
                print(f"Failed to start frontend: {e}")
            except KeyboardInterrupt:
                print("\nShutting down services...")
                backend_process.terminate()
    else:
        print(f"\n❌ System test failed!")
        print("Please fix the issues and run the test again.")
        sys.exit(1)

if __name__ == "__main__":
    main()

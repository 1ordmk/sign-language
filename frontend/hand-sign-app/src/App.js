import React, { useState, useRef, useEffect } from 'react';
import './App.css';

function App() {
  const [isDetecting, setIsDetecting] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(0);
  const [topPredictions, setTopPredictions] = useState([]);
  const [stats, setStats] = useState({
    totalPredictions: 0,
    avgConfidence: 0,
    detectedSigns: new Set()
  });
  const [modelInfo, setModelInfo] = useState(null);
  const [classNames, setClassNames] = useState([]);
  const [isConnected, setIsConnected] = useState(false);
  const [error, setError] = useState(null);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const intervalRef = useRef(null);

  const API_BASE_URL = 'http://localhost:8000';

  // Check backend connection and load model info
  useEffect(() => {
    checkBackendConnection();
    loadModelInfo();
    loadClasses();
  }, []);

  const checkBackendConnection = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`);
      const data = await response.json();
      setIsConnected(data.status === 'healthy');
      if (!data.model_loaded) {
        setError('Model not loaded in backend');
      }
    } catch (error) {
      console.error('Backend connection failed:', error);
      setIsConnected(false);
      setError('Backend not available. Make sure FastAPI server is running on port 8000.');
    }
  };

  const loadModelInfo = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/model_info`);
      const data = await response.json();
      setModelInfo(data);
    } catch (error) {
      console.error('Failed to load model info:', error);
    }
  };

  const loadClasses = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/classes`);
      const data = await response.json();
      setClassNames(data.classes);
    } catch (error) {
      console.error('Failed to load classes:', error);
      // Fallback classes
      setClassNames(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'SPACE', 'DELETE', 'NOTHING']);
    }
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          width: 640, 
          height: 480,
          facingMode: 'user'
        }
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (error) {
      console.error('Error accessing camera:', error);
      setError('Error accessing camera. Please check permissions.');
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(track => track.stop());
      videoRef.current.srcObject = null;
    }
  };

  const captureFrame = () => {
    if (!videoRef.current || !canvasRef.current) return null;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);

    return canvas.toDataURL('image/jpeg', 0.8);
  };

  const sendFrameForPrediction = async () => {
    if (!isConnected) {
      setError('Backend not connected');
      return;
    }

    try {
      const frameData = captureFrame();
      if (!frameData) return;

      // Remove data URL prefix for API
      const base64Data = frameData.split(',')[1];

      const response = await fetch(`${API_BASE_URL}/predict_base64`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ image: base64Data })
      });

      if (!response.ok) {
        throw new Error(`API request failed: ${response.status}`);
      }

      const result = await response.json();

      if (result.hand_detected && result.prediction !== 'NOTHING') {
        setPrediction(result.prediction);
        setConfidence(result.confidence);
        setTopPredictions(result.top_predictions || []);

        // Update stats
        setStats(prev => {
          const newTotal = prev.totalPredictions + 1;
          const newAvg = (prev.avgConfidence * prev.totalPredictions + result.confidence) / newTotal;
          return {
            totalPredictions: newTotal,
            avgConfidence: newAvg,
            detectedSigns: new Set([...prev.detectedSigns, result.prediction])
          };
        });

        setError(null);
      } else {
        setPrediction(null);
        setConfidence(0);
        setTopPredictions([]);
      }

    } catch (error) {
      console.error('Prediction error:', error);
      setError(`Prediction failed: ${error.message}`);
    }
  };

  const startDetection = async () => {
    if (!isConnected) {
      setError('Backend not connected. Please start the FastAPI server.');
      return;
    }

    setIsDetecting(true);
    await startCamera();
    
    // Start prediction loop
    intervalRef.current = setInterval(() => {
      sendFrameForPrediction();
    }, 1000); // Predict every second
  };

  const stopDetection = () => {
    setIsDetecting(false);
    stopCamera();
    
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    
    setPrediction(null);
    setConfidence(0);
    setTopPredictions([]);
  };

  const resetStats = () => {
    setStats({
      totalPredictions: 0,
      avgConfidence: 0,
      detectedSigns: new Set()
    });
    setPrediction(null);
    setConfidence(0);
    setTopPredictions([]);
    setError(null);
  };

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
      stopCamera();
    };
  }, []);

  const getConfidenceColor = (conf) => {
    if (conf >= 0.9) return '#10B981'; // Green
    if (conf >= 0.7) return '#F59E0B'; // Yellow
    return '#EF4444'; // Red
  };

  const getConfidenceLabel = (conf) => {
    if (conf >= 0.9) return 'High';
    if (conf >= 0.7) return 'Medium';
    return 'Low';
  };

  return (
    <div className="app">
      <header className="app-header">
        <h1>Hand Sign Recognition</h1>
        <div className="status-bar">
          <div className="status-item">
            <div 
              className="status-dot" 
              style={{backgroundColor: isConnected ? '#10B981' : '#EF4444'}}
            ></div>
            <span>{isConnected ? 'Backend Connected' : 'Backend Disconnected'}</span>
          </div>
          <div className="status-item">
            <div 
              className="status-dot" 
              style={{backgroundColor: isDetecting ? '#10B981' : '#6B7280'}}
            ></div>
            <span>{isDetecting ? 'Detecting' : 'Stopped'}</span>
          </div>
          {modelInfo && (
            <div className="status-item">
              <div className="status-dot" style={{backgroundColor: '#8B5CF6'}}></div>
              <span>Model: {modelInfo.model_name}</span>
            </div>
          )}
        </div>
      </header>

      <main className="main-content">
        <div className="webcam-section">
          <div className="webcam-container">
            <video
              ref={videoRef}
              className="webcam"
              autoPlay
              playsInline
              muted
            />
            <canvas
              ref={canvasRef}
              style={{ display: 'none' }}
            />
            <div className="hand-detection-overlay">
              <div className="detection-frame">
                <span>Place hand here for detection</span>
              </div>
            </div>
          </div>

          <div className="controls">
            <button
              className="control-btn start"
              onClick={startDetection}
              disabled={isDetecting || !isConnected}
            >
              ▶ Start Detection
            </button>
            <button
              className="control-btn stop"
              onClick={stopDetection}
              disabled={!isDetecting}
            >
              ⏹ Stop
            </button>
            <button
              className="control-btn reset"
              onClick={resetStats}
            >
              🔄 Reset
            </button>
          </div>

          {error && (
            <div className="error-message" style={{
              color: '#FCA5A5', 
              textAlign: 'center', 
              marginTop: '1rem',
              padding: '1rem',
              background: 'rgba(239, 68, 68, 0.1)',
              borderRadius: '8px',
              border: '1px solid rgba(239, 68, 68, 0.3)'
            }}>
              {error}
            </div>
          )}
        </div>

        <div className="results-section">
          <div className="prediction-display">
            <h2>Current Prediction</h2>
            <div className="prediction-result">
              {prediction && prediction !== 'No hand detected' ? (
                <>
                  <div className="main-prediction">
                    <div className="prediction-text">{prediction}</div>
                    <div 
                      className="confidence-badge"
                      style={{backgroundColor: getConfidenceColor(confidence)}}
                    >
                      {getConfidenceLabel(confidence)}
                    </div>
                  </div>
                  
                  {topPredictions.length > 0 && (
                    <div className="top-predictions">
                      <h3>Top Predictions</h3>
                      {topPredictions.slice(0, 3).map((pred, index) => (
                        <div key={index} className="prediction-item">
                          <span>{pred.class}</span>
                          <span className="confidence">
                            {(pred.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <div className="waiting">
                  {isDetecting ? 'Waiting for hand sign...' : 
                   isConnected ? 'Start detection to begin' : 'Connect to backend first'}
                </div>
              )}
            </div>
          </div>

          <div className="stats-panel">
            <h3>Session Statistics</h3>
            <div className="stats-grid">
              <div className="stat-item">
                <span className="stat-label">Total Predictions</span>
                <span className="stat-value">{stats.totalPredictions}</span>
              </div>
              <div className="stat-item">
                <span className="stat-label">Avg Confidence</span>
                <span className="stat-value">
                  {stats.avgConfidence ? `${(stats.avgConfidence * 100).toFixed(1)}%` : '--'}
                </span>
              </div>
              <div className="stat-item">
                <span className="stat-label">Unique Signs</span>
                <span className="stat-value">{stats.detectedSigns.size}</span>
              </div>
              <div className="stat-item">
                <span className="stat-label">Detection Rate</span>
                <span className="stat-value">
                  {stats.totalPredictions ? `${Math.round((stats.detectedSigns.size / stats.totalPredictions) * 100)}%` : '--'}
                </span>
              </div>
            </div>
          </div>

          {modelInfo && (
            <div className="model-info">
              <h3>Model Information</h3>
              <div className="info-grid">
                <div className="info-item">
                  <span>Algorithm:</span>
                  <span>{modelInfo.model_name}</span>
                </div>
                <div className="info-item">
                  <span>Accuracy:</span>
                  <span>{modelInfo.accuracy || 'N/A'}</span>
                </div>
                <div className="info-item">
                  <span>Classes:</span>
                  <span>{modelInfo.num_classes}</span>
                </div>
                <div className="info-item">
                  <span>Features:</span>
                  <span>{modelInfo.num_features}</span>
                </div>
              </div>

              <div className="class-list">
                <h4>Supported Signs</h4>
                <div className="classes">
                  {classNames.map((className, index) => (
                    <span 
                      key={index} 
                      className={`class-badge ${prediction === className ? 'active' : ''}`}
                    >
                      {className}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </main>

      <footer className="app-footer">
        <p>Hand Sign Recognition System - Built with React and FastAPI</p>
        {!isConnected && (
          <p style={{color: '#FCA5A5', marginTop: '0.5rem'}}>
            Make sure your FastAPI backend is running: python main.py
          </p>
        )}
      </footer>
    </div>
  );
}

export default App;

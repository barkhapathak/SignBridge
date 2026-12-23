
import { useEffect, useRef, useState } from 'react'
import logo from './assets/signbridge-logo.png'
import './App.css'

function App() {
  const videoRef = useRef(null)
  const streamRef = useRef(null)

  const [cameraOn, setCameraOn] = useState(false)
  const [cameraError, setCameraError] = useState('')

  // Start Camera
  const startCamera = async () => {
    setCameraError('')

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          'Camera access is not supported. Please use Chrome or Edge.'
        )
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false
      })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }

      setCameraOn(true)

    } catch (error) {
      console.error('Camera error:', error)

      if (error.name === 'NotAllowedError') {
        setCameraError(
          'Camera permission denied. Please allow camera access in your browser.'
        )
      } else if (error.name === 'NotFoundError') {
        setCameraError('No camera found on your device.')
      } else {
        setCameraError(error.message || 'Unable to access camera.')
      }
    }
  }

  // Stop Camera
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setCameraOn(false)
  }

  // Cleanup camera when component unmounts
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }
    }
  }, [])

  return (
    <div className="app">

      {/* Navbar */}
      <nav className="navbar">
        <div className="logo">
          <img src={logo} alt="SignBridge Logo" />
        </div>

        <div className="nav-links">
          <a href="#home">Home</a>
          <a href="#about">About</a>
          <a href="#translator">Translator</a>
        </div>

        <a href="#translator" className="get-started">
          Get Started →
        </a>
      </nav>

      {/* Hero Section */}
      <section className="hero" id="home">

        <div className="hero-content">
          <div className="hero-tag">
            ✨ AI-Powered Sign Language Translator
          </div>

          <h1>
            Breaking Barriers,
            <br />
            <span>Connecting People.</span>
          </h1>

          <p>
            Communicate without limits with AI-powered
            sign language recognition and translation.
          </p>

          <a href="#translator" className="start-button">
            Start Translating →
          </a>
        </div>

        <div className="hero-visual">
          <div className="scan-card">

            <div className="scan-header">
              <span className="live-dot"></span>
              LIVE
            </div>

            <div className="hand-visual">
              <div className="scan-line"></div>
              🤟
              <span className="detection-point point-one"></span>
              <span className="detection-point point-two"></span>
              <span className="detection-point point-three"></span>
            </div>

            <div className="recognition-box">
              <p>Recognized Sign:</p>
              <h2>I Love You</h2>
              <span className="sound-icon">🔊</span>
            </div>

          </div>

          <div className="floating-text">
            AI Hand Detection
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="features" id="about">

        <div className="feature-item">
          <span>⚡</span>
          <p>Real-Time<br />Recognition</p>
        </div>

        <div className="feature-item">
          <span>🌐</span>
          <p>Multiple<br />Languages</p>
        </div>

        <div className="feature-item">
          <span>👥</span>
          <p>Accessible<br />for Everyone</p>
        </div>

        <div className="feature-item">
          <span>♡</span>
          <p>A More Inclusive<br />World</p>
        </div>

      </section>

      {/* Translator Section */}
      <section className="translator-section" id="translator">

        <div className="translator-heading">
          <span className="hero-tag">
            YOUR TRANSLATION SPACE
          </span>

          <h1>
            Sign Language <span>Translator</span>
          </h1>

          <p>
            Show your hand signs in front of the camera
            and let SignBridge help you communicate.
          </p>
        </div>

        <div className="translator-container">

          {/* Camera Area */}
          <div className="camera-card">

            <div className="camera-header">
              <h2>Live Camera</h2>

              <span className="camera-status">
                {cameraOn ? '🟢 Camera On' : 'Camera not started'}
              </span>
            </div>

            <div className="camera-preview">

              <video
                ref={videoRef}
                className={`camera-video ${cameraOn ? 'visible' : ''}`}
                autoPlay
                playsInline
                muted
              />

              {!cameraOn && (
                <div className="camera-placeholder">
                  <span>📷</span>
                  <h3>Your camera preview will appear here</h3>
                  <p>Allow camera access to get started.</p>
                </div>
              )}

            </div>

            <button
              className="start-camera-button"
              type="button"
              onClick={cameraOn ? stopCamera : startCamera}
            >
              {cameraOn ? 'Stop Camera' : 'Start Camera'}
            </button>

            {cameraError && (
              <p className="camera-error">{cameraError}</p>
            )}

          </div>

          {/* Result Area */}
          <div className="result-card">

            <h2>Translation Result</h2>

            <div className="result-box">
              <span>Recognized Sign</span>
              <h3>Waiting for input...</h3>
              <p>Your translated text will appear here.</p>
            </div>

            <div className="result-box">
              <span>Translated Sentence</span>
              <h3>---</h3>
            </div>

            <button className="speak-button" type="button">
              🔊 Speak Translation
            </button>

          </div>

        </div>

        <p className="translator-note">
          Camera is ready for testing. AI sign recognition
          will be integrated in the next development steps.
        </p>

      </section>

    </div>
  )
}

export default App

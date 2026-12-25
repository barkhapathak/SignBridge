
import { useEffect, useRef, useState } from 'react'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import logo from './assets/signbridge-logo.png'
import './App.css'

const TARGET_SAMPLES = 100
const LETTERS = ['A', 'B', 'C', 'D', 'E']
const API_URL = 'http://127.0.0.1:8000'

function App() {
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const canvasRef = useRef(null)
  const landmarkerRef = useRef(null)
  const animationRef = useRef(null)
  const lastStatusRef = useRef('')

  // Dataset references
  const samplesRef = useRef([])
  const countsRef = useRef({ A: 0, B: 0, C: 0, D: 0, E: 0 })
  const collectionRef = useRef({
    isCollecting: false,
    letter: 'A'
  })
  const lastSampleTimeRef = useRef(0)

  // Prediction references
  const lastPredictionTimeRef = useRef(0)
  const predictionInProgressRef = useRef(false)

  // Camera and MediaPipe states
  const [cameraOn, setCameraOn] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [modelReady, setModelReady] = useState(false)
  const [modelError, setModelError] = useState('')
  const [handCount, setHandCount] = useState(0)

  // Dataset states
  const [selectedLetter, setSelectedLetter] = useState('A')
  const [isCollecting, setIsCollecting] = useState(false)
  const [collectedCounts, setCollectedCounts] = useState({
    A: 0,
    B: 0,
    C: 0,
    D: 0,
    E: 0
  })

  // Random Forest prediction states
  const [recognizedSign, setRecognizedSign] = useState('')
  const [confidence, setConfidence] = useState(0)
  const [predictionError, setPredictionError] = useState('')

  // Initialize MediaPipe Hand Landmarker
  useEffect(() => {
    let active = true

    const initializeHandLandmarker = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
        )

        const handLandmarker = await HandLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              modelAssetPath: '/models/hand_landmarker.task',
              delegate: 'CPU'
            },
            runningMode: 'VIDEO',
            numHands: 2
          }
        )

        if (active) {
          landmarkerRef.current = handLandmarker
          setModelReady(true)
          console.log('MediaPipe is ready for two-hand detection!')
        } else {
          handLandmarker.close()
        }
      } catch (error) {
        console.error('MediaPipe initialization error:', error)

        if (active) {
          setModelError('Unable to load the hand detection model.')
        }
      }
    }

    initializeHandLandmarker()

    return () => {
      active = false
      landmarkerRef.current?.close()
      landmarkerRef.current = null
    }
  }, [])

  // Extract 63 normalized features from 21 landmarks
  const extractFeatures = (landmarks) => {
    const wrist = landmarks[0]

    let maxDistance = 0

    landmarks.forEach((point) => {
      const distance = Math.sqrt(
        Math.pow(point.x - wrist.x, 2) +
        Math.pow(point.y - wrist.y, 2)
      )

      maxDistance = Math.max(maxDistance, distance)
    })

    if (maxDistance === 0) return null

    const features = []

    landmarks.forEach((point) => {
      features.push(
        (point.x - wrist.x) / maxDistance,
        (point.y - wrist.y) / maxDistance,
        (point.z - wrist.z) / maxDistance
      )
    })

    return features
  }

  // Draw landmarks for both hands
  const drawLandmarks = (allHands, canvas) => {
    const ctx = canvas.getContext('2d')
    const width = canvas.width
    const height = canvas.height

    ctx.clearRect(0, 0, width, height)

    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4],
      [0, 5], [5, 6], [6, 7], [7, 8],
      [5, 9], [9, 10], [10, 11], [11, 12],
      [9, 13], [13, 14], [14, 15], [15, 16],
      [13, 17], [17, 18], [18, 19], [19, 20],
      [0, 17]
    ]

    allHands.forEach((landmarks, handIndex) => {
      ctx.beginPath()
      ctx.strokeStyle = handIndex === 0 ? '#a78bfa' : '#22c55e'
      ctx.lineWidth = 3

      connections.forEach(([start, end]) => {
        const point1 = landmarks[start]
        const point2 = landmarks[end]

        ctx.moveTo(point1.x * width, point1.y * height)
        ctx.lineTo(point2.x * width, point2.y * height)
      })

      ctx.stroke()

      landmarks.forEach((point) => {
        ctx.beginPath()
        ctx.arc(
          point.x * width,
          point.y * height,
          5,
          0,
          2 * Math.PI
        )

        ctx.fillStyle = '#ffffff'
        ctx.fill()
        ctx.strokeStyle = handIndex === 0 ? '#7555c7' : '#16a34a'
        ctx.lineWidth = 2
        ctx.stroke()
      })
    })
  }

  // Send features to Python Random Forest API
  const predictGesture = async (features) => {
    if (predictionInProgressRef.current) return

    predictionInProgressRef.current = true

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ features })
      })

      if (!response.ok) {
        throw new Error('Prediction API request failed')
      }

      const data = await response.json()

      setRecognizedSign(data.prediction)
      setConfidence(data.confidence)
      setPredictionError('')
    } catch (error) {
      console.error('Prediction error:', error)
      setPredictionError(
        'Unable to connect to the ML API. Check whether Python server is running.'
      )
    } finally {
      predictionInProgressRef.current = false
    }
  }

  // Real-time hand detection, dataset collection and prediction
  useEffect(() => {
    if (!cameraOn || !modelReady) return

    let active = true

    const detectHand = () => {
      if (!active) return

      const video = videoRef.current
      const canvas = canvasRef.current
      const landmarker = landmarkerRef.current

      if (
        video &&
        canvas &&
        landmarker &&
        video.readyState >= 2 &&
        video.videoWidth > 0
      ) {
        if (
          canvas.width !== video.videoWidth ||
          canvas.height !== video.videoHeight
        ) {
          canvas.width = video.videoWidth
          canvas.height = video.videoHeight
        }

        try {
          const results = landmarker.detectForVideo(
            video,
            performance.now()
          )

          const allHands = results.landmarks || []

          drawLandmarks(allHands, canvas)

          const count = allHands.length

          if (lastStatusRef.current !== String(count)) {
            lastStatusRef.current = String(count)
            setHandCount(count)
          }

          const now = performance.now()
          const collection = collectionRef.current

          // Dataset collection: exactly one hand
          if (
            collection.isCollecting &&
            count === 1 &&
            now - lastSampleTimeRef.current >= 150
          ) {
            const features = extractFeatures(allHands[0])
            const letter = collection.letter
            const currentCount = countsRef.current[letter] || 0

            if (features && currentCount < TARGET_SAMPLES) {
              samplesRef.current.push({
                label: letter,
                features
              })

              const updatedCounts = {
                ...countsRef.current,
                [letter]: currentCount + 1
              }

              countsRef.current = updatedCounts
              setCollectedCounts(updatedCounts)

              lastSampleTimeRef.current = now

              if (currentCount + 1 >= TARGET_SAMPLES) {
                collectionRef.current.isCollecting = false
                setIsCollecting(false)
              }
            }
          }

          // Live Random Forest prediction
          if (
            count === 1 &&
            !collectionRef.current.isCollecting &&
            now - lastPredictionTimeRef.current >= 500 &&
            !predictionInProgressRef.current
          ) {
            const features = extractFeatures(allHands[0])

            if (features) {
              lastPredictionTimeRef.current = now
              predictGesture(features)
            }
          }

          // Do not predict while collecting or when hand is missing
          if (count !== 1 || collectionRef.current.isCollecting) {
            if (recognizedSign !== '') {
              setRecognizedSign('')
              setConfidence(0)
            }
          }
        } catch (error) {
          console.error('Hand detection error:', error)
        }
      }

      if (active) {
        animationRef.current = requestAnimationFrame(detectHand)
      }
    }

    animationRef.current = requestAnimationFrame(detectHand)

    return () => {
      active = false

      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current)
      }

      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d')
        ctx.clearRect(
          0,
          0,
          canvasRef.current.width,
          canvasRef.current.height
        )
      }

      lastStatusRef.current = ''
      setHandCount(0)
    }
  }, [cameraOn, modelReady, recognizedSign])

  // Start Camera
  const startCamera = async () => {
    setCameraError('')
    setPredictionError('')
    setRecognizedSign('')
    setConfidence(0)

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
        await videoRef.current.play()
      }

      lastPredictionTimeRef.current = 0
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
    collectionRef.current.isCollecting = false
    setIsCollecting(false)

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d')
      ctx.clearRect(
        0,
        0,
        canvasRef.current.width,
        canvasRef.current.height
      )
    }

    setCameraOn(false)
    setHandCount(0)
    setRecognizedSign('')
    setConfidence(0)
    setPredictionError('')
    predictionInProgressRef.current = false
  }

  // Select dataset letter
  const handleLetterChange = (event) => {
    const letter = event.target.value

    setSelectedLetter(letter)
    collectionRef.current.letter = letter
  }

  // Start collecting samples
  const startCollection = () => {
    if (!cameraOn || !modelReady) {
      setCameraError('Please start the camera before collecting samples.')
      return
    }

    if (countsRef.current[selectedLetter] >= TARGET_SAMPLES) {
      setCameraError(
        `All samples for ${selectedLetter} are already collected.`
      )
      return
    }

    setCameraError('')
    setRecognizedSign('')
    setConfidence(0)
    lastSampleTimeRef.current = 0

    collectionRef.current = {
      isCollecting: true,
      letter: selectedLetter
    }

    setIsCollecting(true)
  }

  // Stop collecting samples
  const stopCollection = () => {
    collectionRef.current.isCollecting = false
    setIsCollecting(false)
  }

  // Download dataset as CSV
  const downloadDataset = () => {
    if (samplesRef.current.length === 0) {
      setCameraError('Please collect some samples first.')
      return
    }

    const headers = [
      'label',
      ...Array.from({ length: 63 }, (_, index) => `f${index}`)
    ]

    const rows = samplesRef.current.map(sample => [
      sample.label,
      ...sample.features
    ])

    const csvContent = [
      headers.join(','),
      ...rows.map(row => row.join(','))
    ].join('\n')

    const blob = new Blob([csvContent], {
      type: 'text/csv;charset=utf-8;'
    })

    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')

    link.href = url
    link.download = 'signbridge_dataset.csv'
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)

    setTimeout(() => URL.revokeObjectURL(url), 1000)
    setCameraError('')
  }

  // Reset dataset
  const resetDataset = () => {
    collectionRef.current.isCollecting = false
    setIsCollecting(false)

    samplesRef.current = []

    const emptyCounts = {
      A: 0,
      B: 0,
      C: 0,
      D: 0,
      E: 0
    }

    countsRef.current = emptyCounts
    setCollectedCounts(emptyCounts)
    setCameraError('')
  }

  // Text to speech
  const speakTranslation = () => {
    if (!recognizedSign || !('speechSynthesis' in window)) return

    window.speechSynthesis.cancel()

    const speech = new SpeechSynthesisUtterance(recognizedSign)
    speech.lang = 'en-US'
    speech.rate = 0.9

    window.speechSynthesis.speak(speech)
  }

  // Cleanup
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop())
      }

      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current)
      }

      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel()
      }
    }
  }, [])

  const totalSamples = Object.values(collectedCounts).reduce(
    (total, count) => total + count,
    0
  )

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
              <h2>SignBridge AI</h2>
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

            <div
              className="camera-preview"
              style={{
                position: 'relative',
                overflow: 'hidden'
              }}
            >
              <video
                ref={videoRef}
                className={`camera-video ${cameraOn ? 'visible' : ''}`}
                autoPlay
                playsInline
                muted
              />

              <canvas
                ref={canvasRef}
                style={{
                  position: 'absolute',
                  top: 0,
                  left: 0,
                  width: '100%',
                  height: '100%',
                  objectFit: 'fill',
                  transform: 'scaleX(-1)',
                  pointerEvents: 'none'
                }}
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

            {modelError && (
              <p className="camera-error">{modelError}</p>
            )}

            <p style={{ marginTop: '12px', fontSize: '14px' }}>
              {!modelReady
                ? 'Loading MediaPipe model...'
                : !cameraOn
                  ? 'AI model ready. Start your camera.'
                  : handCount === 2
                    ? 'Both hands detected! 42 landmarks tracked.'
                    : handCount === 1
                      ? 'One hand detected! 21 landmarks tracked.'
                      : 'Searching for your hands...'}
            </p>
          </div>

          {/* Result Area */}
          <div className="result-card">

            <h2>Translation Result</h2>

            <div className="result-box">
              <span>Hand Detection</span>

              <h3>
                {!modelReady
                  ? 'Loading model...'
                  : !cameraOn
                    ? 'Waiting for camera...'
                    : handCount === 2
                      ? 'Both Hands Detected ✓'
                      : handCount === 1
                        ? 'One Hand Detected ✓'
                        : 'No Hand Detected'}
              </h3>

              <p>
                {handCount === 2
                  ? 'Both hands are being tracked successfully.'
                  : handCount === 1
                    ? 'One hand is being tracked successfully.'
                    : 'Show your hands in front of the camera.'}
              </p>
            </div>

            <div className="result-box">
              <span>Detected Hands</span>
              <h3>{handCount} / 2</h3>
              <p>Maximum 42 landmarks can be tracked.</p>
            </div>

            <div className="result-box">
              <span>Recognized Sign</span>

              <h3>
                {isCollecting
                  ? 'Dataset collection in progress...'
                  : recognizedSign || 'Waiting for gesture...'}
              </h3>

              <p>
                {isCollecting
                  ? 'Live prediction is paused during dataset collection.'
                  : recognizedSign
                    ? `Random Forest Confidence: ${confidence}%`
                    : predictionError ||
                      'Show exactly one hand and try ASL letters A–E.'}
              </p>
            </div>

            <button
              className="speak-button"
              type="button"
              disabled={!recognizedSign || isCollecting}
              onClick={speakTranslation}
            >
              🔊 Speak Translation
            </button>

          </div>
        </div>

        {/* Dataset Collection Panel */}
        <div
          style={{
            maxWidth: '900px',
            margin: '45px auto 0',
            padding: '28px',
            background: '#ffffff',
            borderRadius: '18px',
            boxShadow: '0 8px 30px rgba(0,0,0,0.07)'
          }}
        >
          <div style={{ textAlign: 'center', marginBottom: '25px' }}>
            <span className="hero-tag">MACHINE LEARNING</span>
            <h2 style={{ marginTop: '12px' }}>
              ASL Dataset Collection
            </h2>
            <p>
              Collect hand gesture samples to train your
              Random Forest model.
            </p>
          </div>

          <div style={{ marginBottom: '20px' }}>
            <label
              htmlFor="letter-select"
              style={{ display: 'block', marginBottom: '8px' }}
            >
              Select ASL Letter
            </label>

            <select
              id="letter-select"
              value={selectedLetter}
              onChange={handleLetterChange}
              disabled={isCollecting}
              style={{
                width: '100%',
                padding: '12px',
                borderRadius: '9px',
                border: '1px solid #ddd',
                fontSize: '16px'
              }}
            >
              {LETTERS.map(letter => (
                <option key={letter} value={letter}>
                  Letter {letter}
                </option>
              ))}
            </select>
          </div>

          <div
            style={{
              display: 'flex',
              gap: '12px',
              flexWrap: 'wrap',
              justifyContent: 'center'
            }}
          >
            {!isCollecting ? (
              <button
                type="button"
                onClick={startCollection}
                disabled={
                  !cameraOn ||
                  !modelReady ||
                  collectedCounts[selectedLetter] >= TARGET_SAMPLES
                }
                style={{
                  padding: '12px 22px',
                  border: 'none',
                  borderRadius: '9px',
                  background: '#7555c7',
                  color: 'white',
                  cursor: 'pointer'
                }}
              >
                Start Collecting {selectedLetter}
              </button>
            ) : (
              <button
                type="button"
                onClick={stopCollection}
                style={{
                  padding: '12px 22px',
                  border: 'none',
                  borderRadius: '9px',
                  background: '#dc3545',
                  color: 'white',
                  cursor: 'pointer'
                }}
              >
                Stop Collection
              </button>
            )}

            <button
              type="button"
              onClick={downloadDataset}
              disabled={totalSamples === 0}
              style={{
                padding: '12px 22px',
                border: 'none',
                borderRadius: '9px',
                background: '#198754',
                color: 'white',
                cursor: 'pointer'
              }}
            >
              Download CSV
            </button>

            <button
              type="button"
              onClick={resetDataset}
              style={{
                padding: '12px 22px',
                border: '1px solid #ddd',
                borderRadius: '9px',
                background: '#f5f5f5',
                cursor: 'pointer'
              }}
            >
              Reset Dataset
            </button>
          </div>

          <div style={{ marginTop: '25px' }}>
            <h3>Collection Progress</h3>

            {LETTERS.map(letter => {
              const count = collectedCounts[letter]
              const percentage = (count / TARGET_SAMPLES) * 100

              return (
                <div key={letter} style={{ marginTop: '16px' }}>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      marginBottom: '6px'
                    }}
                  >
                    <strong>Letter {letter}</strong>
                    <span>{count} / {TARGET_SAMPLES}</span>
                  </div>

                  <div
                    style={{
                      height: '10px',
                      background: '#eeeeee',
                      borderRadius: '20px',
                      overflow: 'hidden'
                    }}
                  >
                    <div
                      style={{
                        height: '100%',
                        width: `${percentage}%`,
                        background: '#7555c7',
                        transition: 'width 0.2s'
                      }}
                    />
                  </div>
                </div>
              )
            })}
          </div>

          <div
            style={{
              marginTop: '25px',
              padding: '16px',
              background: '#f5f2fc',
              borderRadius: '10px',
              textAlign: 'center'
            }}
          >
            <h3>{totalSamples} / 500 Total Samples</h3>

            <p>
              {isCollecting
                ? `Collecting letter ${selectedLetter}... Keep one hand visible.`
                : handCount === 2
                  ? 'For dataset collection, keep only one hand visible.'
                  : handCount === 1
                    ? 'One hand detected. Ready for collection or prediction.'
                    : 'Show exactly one hand in front of the camera.'}
            </p>
          </div>
        </div>

        <p className="translator-note">
          {modelReady
            ? 'MediaPipe hand detection is ready. Random Forest API is used for live A–E recognition.'
            : 'Loading AI hand detection model...'}
        </p>

      </section>
    </div>
  )
}

export default App

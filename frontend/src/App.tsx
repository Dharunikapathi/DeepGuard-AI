import { useState, useEffect, useRef } from 'react';
import './App.css';

interface ClassifierResult {
  classification: string;
  confidence: number;
}

interface CombinedResponse {
  status: string;
  image_filename: string;
  audio_filename: string | null;
  face_result: ClassifierResult;
  voice_result: ClassifierResult | null;
  trust_score: number;
  classification: string;
  reason: string;
}

// Client-side PCM WAV Encoder
function encodeWAV(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  
  const writeString = (view: DataView, offset: number, string: string) => {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  };
  
  /* RIFF identifier */
  writeString(view, 0, 'RIFF');
  /* file length */
  view.setUint32(4, 36 + samples.length * 2, true);
  /* RIFF type */
  writeString(view, 8, 'WAVE');
  /* format chunk identifier */
  writeString(view, 12, 'fmt ');
  /* format chunk length */
  view.setUint32(16, 16, true);
  /* sample format (raw PCM is 1) */
  view.setUint16(20, 1, true);
  /* channel count (mono is 1) */
  view.setUint16(22, 1, true);
  /* sample rate */
  view.setUint32(24, sampleRate, true);
  /* byte rate (sample rate * block align) */
  view.setUint32(28, sampleRate * 2, true);
  /* block align (channel count * bytes per sample) */
  view.setUint16(32, 2, true);
  /* bits per sample */
  view.setUint16(34, 16, true);
  /* data chunk identifier */
  writeString(view, 36, 'data');
  /* data chunk length */
  view.setUint32(40, samples.length * 2, true);
  
  // Write samples as 16-bit integers
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  
  return new Blob([buffer], { type: 'audio/wav' });
}

// Client-side Video Frame Extractor
const extractVideoFrame = (file: File): Promise<Blob> => {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    video.preload = 'metadata';
    video.muted = true;
    video.playsInline = true;
    
    const videoUrl = URL.createObjectURL(file);
    video.src = videoUrl;
    
    video.onloadedmetadata = () => {
      // Seek to 1 second or middle of the video if shorter
      const seekTime = Math.min(1.0, video.duration / 2);
      video.currentTime = seekTime;
    };
    
    video.onseeked = () => {
      const canvas = document.createElement('canvas');
      canvas.width = 299;
      canvas.height = 299;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        // Center crop square
        const size = Math.min(video.videoWidth, video.videoHeight) || 300;
        const x = (video.videoWidth - size) / 2;
        const y = (video.videoHeight - size) / 2;
        ctx.drawImage(video, x, y, size, size, 0, 0, 299, 299);
        
        canvas.toBlob((blob) => {
          URL.revokeObjectURL(videoUrl);
          if (blob) {
            resolve(blob);
          } else {
            reject(new Error("Failed to capture image blob from canvas"));
          }
        }, 'image/jpeg');
      } else {
        URL.revokeObjectURL(videoUrl);
        reject(new Error("Canvas context unavailable"));
      }
    };
    
    video.onerror = (err) => {
      URL.revokeObjectURL(videoUrl);
      reject(err);
    };
  });
};

function App() {
  const [activeTab, setActiveTab] = useState<'live' | 'call' | 'upload'>('live');
  const [isDetecting, setIsDetecting] = useState(false);
  const [stream, setStream] = useState<MediaStream | null>(null);
  
  // File Upload States
  const [faceFile, setFaceFile] = useState<File | null>(null);
  const [voiceFile, setVoiceFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  
  // Detection Results States
  const [trustScore, setTrustScore] = useState<number | null>(null);
  const [classification, setClassification] = useState<string | null>(null);
  const [reason, setReason] = useState<string | null>(null);
  const [faceResult, setFaceResult] = useState<ClassifierResult | null>(null);
  const [voiceResult, setVoiceResult] = useState<ClassifierResult | null>(null);
  
  // Status Log for visual feedback
  const [statusLog, setStatusLog] = useState<string>("Scanner ready. Select a mode to begin.");
  const [isPosting, setIsPosting] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const audioSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const recordedSamplesRef = useRef<number[]>([]);

  // Helper to reset analysis states
  const resetAnalysis = () => {
    setTrustScore(null);
    setClassification(null);
    setReason(null);
    setFaceResult(null);
    setVoiceResult(null);
  };

  // Start Webcam and Microphone Streams
  const startScan = async () => {
    setStatusLog("Requesting camera and microphone permissions...");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const errorMsg = "WebRTC media devices are not supported or available. Note: Camera/mic access requires a secure context (HTTPS or localhost).";
      setStatusLog(`Error: ${errorMsg}`);
      alert(errorMsg);
      return;
    }
    
    try {
      const userStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: true
      });
      setStream(userStream);
      setIsDetecting(true);
      setStatusLog("WebRTC stream active. Starting continuous scanning loop...");
      
      // Reset previous results
      setTrustScore(null);
      setClassification(null);
      setReason(null);
      setFaceResult(null);
      setVoiceResult(null);
    } catch (err: any) {
      console.error("WebRTC Error:", err);
      setStatusLog(`Error: Could not access camera or microphone. (${err.message || err})`);
      alert(`Permission denied or device unavailable: ${err.message || err}`);
    }
  };

  // Start Screen Share Call Scan
  const startCallScan = async () => {
    setStatusLog("Requesting screen share permissions for call scan...");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      const errorMsg = "WebRTC getDisplayMedia is not supported in this browser/context. Secure context is required.";
      setStatusLog(`Error: ${errorMsg}`);
      alert(errorMsg);
      return;
    }
    
    try {
      const displayStream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: true // Request audio track if available
      });
      
      // Handle when user clicks the native browser "Stop sharing" button
      if (displayStream.getVideoTracks().length > 0) {
        displayStream.getVideoTracks()[0].onended = () => {
          stopScan();
        };
      }
      
      setStream(displayStream);
      setIsDetecting(true);
      
      const hasAudio = displayStream.getAudioTracks().length > 0;
      if (hasAudio) {
        setStatusLog("Screen share active (audio detected). Starting continuous analysis loop...");
      } else {
        setStatusLog("Screen share active (no audio detected - video-only analysis active). Starting analysis loop...");
      }
      
      // Reset previous results
      setTrustScore(null);
      setClassification(null);
      setReason(null);
      setFaceResult(null);
      setVoiceResult(null);
    } catch (err: any) {
      console.error("getDisplayMedia Error:", err);
      setStatusLog(`Error: Screen share initiation failed. (${err.message || err})`);
    }
  };

  // Stop Webcam/Screen Streams
  const stopScan = () => {
    setStatusLog("Stopping scanner...");
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
    setIsDetecting(false);
    setStatusLog("Scanner offline.");
  };

  // Periodic capture cycle using Web Audio API (Shared for Webcam & Call modes)
  useEffect(() => {
    if (!isDetecting || !stream) return;

    let active = true;
    let timeoutId: NodeJS.Timeout;

    const runCaptureCycle = () => {
      if (!active) return;

      const hasAudio = stream.getAudioTracks().length > 0;
      recordedSamplesRef.current = [];

      if (hasAudio) {
        setStatusLog("Capturing audio sample (2.5s)...");
        try {
          // Create Web Audio Context downsampled to 16000Hz (matching model requirements)
          const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
          const audioContext = new AudioContextClass({ sampleRate: 16000 });
          audioContextRef.current = audioContext;

          const source = audioContext.createMediaStreamSource(stream);
          audioSourceRef.current = source;

          // ScriptProcessor collects mono channel samples in real-time
          const scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
          scriptProcessorRef.current = scriptProcessor;

          scriptProcessor.onaudioprocess = (event) => {
            const inputBuffer = event.inputBuffer.getChannelData(0);
            recordedSamplesRef.current.push(...inputBuffer);
          };

          source.connect(scriptProcessor);
          scriptProcessor.connect(audioContext.destination);
        } catch (err: any) {
          console.error("Audio Web API node setup failed:", err);
        }
      } else {
        setStatusLog("Monitoring call video feed (no audio detected)...");
      }

      // Schedule stop and backend transmission after 2.5 seconds
      setTimeout(async () => {
        if (!active) return;

        setStatusLog("Processing feeds and capturing frame...");

        // Terminate audio nodes cleanly if running
        if (hasAudio) {
          if (scriptProcessorRef.current) {
            scriptProcessorRef.current.disconnect();
            scriptProcessorRef.current.onaudioprocess = null;
            scriptProcessorRef.current = null;
          }
          if (audioSourceRef.current) {
            audioSourceRef.current.disconnect();
            audioSourceRef.current = null;
          }
          if (audioContextRef.current) {
            audioContextRef.current.close();
            audioContextRef.current = null;
          }
        }

        // Encode samples if audio exists
        const audioBlob = hasAudio ? encodeWAV(new Float32Array(recordedSamplesRef.current), 16000) : null;

        // Extract frame from video element using canvas
        const canvas = document.createElement('canvas');
        canvas.width = 299;
        canvas.height = 299;
        const ctx = canvas.getContext('2d');

        if (ctx && videoRef.current) {
          const video = videoRef.current;
          
          // Crop center square
          const size = Math.min(video.videoWidth, video.videoHeight) || 480;
          const x = (video.videoWidth - size) / 2;
          const y = (video.videoHeight - size) / 2;

          ctx.drawImage(video, x, y, size, size, 0, 0, 299, 299);

          canvas.toBlob(async (imageBlob) => {
            if (!imageBlob || !active) return;

            setIsPosting(true);
            setStatusLog("Transmitting payload to DeepGuard AI backend...");

            const formData = new FormData();
            formData.append('image_file', imageBlob, 'frame.jpg');
            if (audioBlob) {
              formData.append('audio_file', audioBlob, 'audio.wav');
            }

            try {
              const response = await fetch('http://localhost:8001/api/detect-combined', {
                method: 'POST',
                body: formData
              });

              if (response.ok) {
                const result: CombinedResponse = await response.json();
                if (active) {
                  setTrustScore(result.trust_score);
                  setClassification(result.classification);
                  setReason(result.reason);
                  setFaceResult(result.face_result);
                  setVoiceResult(result.voice_result);
                  setStatusLog(`Analysis completed. Trust Score: ${result.trust_score}% (${result.classification}).`);
                }
              } else {
                console.error("API Error Response:", await response.text());
                setStatusLog("API Error: Backend returned non-200 response.");
              }
            } catch (err: any) {
              console.error("Transmission error:", err);
              setStatusLog(`Connection Error: ${err.message || err}`);
            } finally {
              if (active) setIsPosting(false);
            }

            // Run the next cycle after a 2.5 second delay
            if (active) {
              timeoutId = setTimeout(runCaptureCycle, 2500);
            }
          }, 'image/jpeg');
        } else {
          // Video element not ready, wait and try again
          setStatusLog("Video feed indexing... retrying in 2.5s");
          if (active) {
            timeoutId = setTimeout(runCaptureCycle, 2500);
          }
        }
      }, 2500);
    };

    runCaptureCycle();

    return () => {
      active = false;
      if (timeoutId) clearTimeout(timeoutId);
      
      // Cleanup Audio nodes if still running
      if (scriptProcessorRef.current) {
        scriptProcessorRef.current.disconnect();
        scriptProcessorRef.current.onaudioprocess = null;
        scriptProcessorRef.current = null;
      }
      if (audioSourceRef.current) {
        audioSourceRef.current.disconnect();
        audioSourceRef.current = null;
      }
      if (audioContextRef.current) {
        audioContextRef.current.close();
        audioContextRef.current = null;
      }
    };
  }, [isDetecting, stream]);

  // Bind stream to video element when stream or videoRef becomes available
  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
    }
  }, [stream, isDetecting]);

  // File Upload Handlers
  const handleUploadAnalysis = async () => {
    if (!faceFile && !voiceFile) {
      alert("Please select at least one face or voice file for analysis.");
      return;
    }

    setIsUploading(true);
    setStatusLog("Initiating file uploads and media analysis...");
    
    // Reset previous results
    setTrustScore(null);
    setClassification(null);
    setReason(null);
    setFaceResult(null);
    setVoiceResult(null);

    try {
      let imageBlob: Blob | null = null;
      
      // If face file is selected, handle video frame extraction or direct image blob
      if (faceFile) {
        if (faceFile.type.startsWith('video/')) {
          setStatusLog("Extracting representative video frame client-side...");
          imageBlob = await extractVideoFrame(faceFile);
        } else {
          imageBlob = faceFile;
        }
      }

      // 1. Both Face & Voice are selected -> combined endpoint
      if (imageBlob && voiceFile) {
        setStatusLog("Uploading combined face and voice media to fusion backend...");
        const formData = new FormData();
        formData.append('image_file', imageBlob, 'frame.jpg');
        formData.append('audio_file', voiceFile, 'audio.wav');

        const response = await fetch('http://localhost:8001/api/detect-combined', {
          method: 'POST',
          body: formData
        });

        if (response.ok) {
          const result: CombinedResponse = await response.json();
          setTrustScore(result.trust_score);
          setClassification(result.classification);
          setReason(result.reason);
          setFaceResult(result.face_result);
          setVoiceResult(result.voice_result);
          setStatusLog("Multi-modal analysis complete.");
        } else {
          throw new Error(await response.text());
        }
      } 
      // 2. Only Face is selected -> /api/detect
      else if (imageBlob) {
        setStatusLog("Uploading face media to image deepfake detector...");
        const formData = new FormData();
        formData.append('file', imageBlob, faceFile?.name || 'face.jpg');

        const response = await fetch('http://localhost:8001/api/detect', {
          method: 'POST',
          body: formData
        });

        if (response.ok) {
          const result = await response.json();
          const isReal = result.classification === 'real';
          const conf = result.confidence;
          const score = isReal ? conf * 100 : (1.0 - conf) * 100;
          const roundedScore = Math.round(score * 10) / 10;
          
          let label = "Likely Fake";
          if (roundedScore >= 75) label = "Likely Real";
          else if (roundedScore >= 40) label = "Suspicious";

          setTrustScore(roundedScore);
          setClassification(label);
          setFaceResult({ classification: result.classification, confidence: conf });
          setVoiceResult(null);
          
          const desc = isReal 
            ? `Face appears natural (${(conf * 100).toFixed(1)}% real)`
            : `Face shows signs of deepfake manipulation (${(conf * 100).toFixed(1)}% fake)`;
          setReason(`${desc} - flagged as ${label}.`);
          setStatusLog("Face deepfake analysis complete.");
        } else {
          throw new Error(await response.text());
        }
      } 
      // 3. Only Voice is selected -> /api/detect-voice
      else if (voiceFile) {
        setStatusLog("Uploading voice media to clone detector...");
        const formData = new FormData();
        formData.append('file', voiceFile, voiceFile.name);

        const response = await fetch('http://localhost:8001/api/detect-voice', {
          method: 'POST',
          body: formData
        });

        if (response.ok) {
          const result = await response.json();
          const isReal = result.classification === 'real voice';
          const conf = result.confidence;
          const score = isReal ? conf * 100 : (1.0 - conf) * 100;
          const roundedScore = Math.round(score * 10) / 10;
          
          let label = "Likely Fake";
          if (roundedScore >= 75) label = "Likely Real";
          else if (roundedScore >= 40) label = "Suspicious";

          setTrustScore(roundedScore);
          setClassification(label);
          setFaceResult(null);
          setVoiceResult({ classification: result.classification, confidence: conf });
          
          const desc = isReal 
            ? `voice appears natural (${(conf * 100).toFixed(1)}% real)`
            : `voice shows signs of cloning (${(conf * 100).toFixed(1)}% cloned)`;
          setReason(`${desc} - flagged as ${label}.`);
          setStatusLog("Voice clone analysis complete.");
        } else {
          throw new Error(await response.text());
        }
      }

    } catch (err: any) {
      console.error("Upload error:", err);
      setStatusLog(`Analysis Failed: ${err.message || err}`);
      alert(`Media analysis failed: ${err.message || err}`);
    } finally {
      setIsUploading(false);
    }
  };

  // SVG Gauge constants
  const radius = 40;
  const circumference = 2 * Math.PI * radius; // ~251.2
  const strokeOffset = trustScore !== null 
    ? circumference - (circumference * trustScore) / 100 
    : circumference;

  // Determine color theme for the Trust Score gauge
  const getScoreTheme = () => {
    if (trustScore === null) return { color: 'var(--text-muted)', class: 'inactive' };
    if (trustScore >= 75) return { color: 'var(--success)', class: 'real' };
    if (trustScore >= 40) return { color: '#f59e0b', class: 'suspicious' }; // Warm Yellow
    return { color: 'var(--error)', class: 'fake' };
  };

  const theme = getScoreTheme();

  return (
    <div className="app-container">
      <header>
        <div className="logo-container">
          <div className="logo-shield">
            <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path d="M12 2L3 7v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V7l-9-5zm0 18.92c-3.75-1.07-6.5-5.02-6.5-9.42v-4.4l6.5-3.6 6.5 3.6v4.4c0 4.4-2.75 8.35-6.5 9.42z"/>
            </svg>
          </div>
          <h1 className="title-gradient">DeepGuard AI</h1>
        </div>
        <p className="subtitle">Real-Time Biometric Deepfake & Voice Spoofing Analysis</p>
      </header>

      {/* Tabs Navigation */}
      <nav className="tabs-container">
        <button 
          className={`tab-btn ${activeTab === 'live' ? 'active' : ''}`}
          onClick={() => {
            if (isDetecting) stopScan();
            resetAnalysis();
            setActiveTab('live');
            setStatusLog("Scanner ready. Click 'Start Live Scan' to begin.");
          }}
        >
          Live Biometric Scan
        </button>
        <button 
          className={`tab-btn ${activeTab === 'call' ? 'active' : ''}`}
          onClick={() => {
            if (isDetecting) stopScan();
            resetAnalysis();
            setActiveTab('call');
            setStatusLog("Screen scanner ready. Click 'Scan Video Call' to begin.");
          }}
        >
          Scan Video Call
        </button>
        <button 
          className={`tab-btn ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => {
            if (isDetecting) stopScan();
            resetAnalysis();
            setActiveTab('upload');
            setStatusLog("Media payload upload ready. Select files to analyze.");
          }}
        >
          Upload & Analyze File
        </button>
      </nav>

      <main className="dashboard-grid">
        {/* Left Panel: Inputs (Webcam, Screen Share, or File Uploads) */}
        <section className="feed-panel">
          {activeTab === 'live' && (
            <>
              <h3 className="feature-title" style={{ marginBottom: '1.25rem' }}>Live Biometric Feed</h3>
              
              <div className="video-container">
                {isDetecting ? (
                  <>
                    <video 
                      ref={videoRef} 
                      className="video-element" 
                      autoPlay 
                      playsInline 
                      muted
                    />
                    <div className="scanner-overlay">
                      <div className="grid-overlay"></div>
                      <div className="scan-line"></div>
                    </div>
                    <div className="recording-indicator">
                      <span className="rec-dot"></span>
                      Scanner Live
                    </div>
                  </>
                ) : (
                  <div className="stream-placeholder">
                    <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                      <path d="M17 10.5V7c0-.55-.45-1-1-1H4c-.55 0-1 .45-1 1v10c0 .55.45 1 1 1h12c.55 0 1-.45 1-1v-3.5l4 4v-11l-4 4zM14 16H5V8h9v8z"/>
                    </svg>
                    <p>Scanner Offline</p>
                    <p style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>Start the live scan to initiate local video and audio monitoring.</p>
                  </div>
                )}
              </div>

              <button 
                className={`toggle-btn ${isDetecting ? 'active' : ''}`} 
                onClick={isDetecting ? stopScan : startScan}
              >
                {isDetecting ? "Stop Live Scan" : "Start Live Scan"}
              </button>
            </>
          )}

          {activeTab === 'call' && (
            <>
              <h3 className="feature-title" style={{ marginBottom: '1.25rem' }}>Video Call Screen Share</h3>
              
              <div className="video-container">
                {isDetecting ? (
                  <>
                    <video 
                      ref={videoRef} 
                      className="video-element" 
                      autoPlay 
                      playsInline 
                      muted
                    />
                    <div className="scanner-overlay">
                      <div className="grid-overlay"></div>
                      <div className="scan-line"></div>
                    </div>
                    {stream && stream.getAudioTracks().length === 0 ? (
                      <div className="recording-indicator" style={{ background: 'rgba(245, 158, 11, 0.2)', border: '1px solid rgba(245, 158, 11, 0.4)' }}>
                        <span className="rec-dot" style={{ backgroundColor: '#f59e0b', boxShadow: '0 0 8px #f59e0b' }}></span>
                        Call Scan (Video-Only)
                      </div>
                    ) : (
                      <div className="recording-indicator">
                        <span className="rec-dot"></span>
                        Scanning Video Call
                      </div>
                    )}
                  </>
                ) : (
                  <div className="stream-placeholder">
                    <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                      <path d="M21 3H3c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h5v2h8v-2h5c1.1 0 1.99-.9 1.99-2L23 5c0-1.1-.9-2-2-2zm0 14H3V5h18v12z"/>
                    </svg>
                    <p>Screen Scanner Offline</p>
                    <p style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>Select a browser tab or window showing a video call to scan it in real-time.</p>
                  </div>
                )}
              </div>

              {isDetecting && stream && stream.getAudioTracks().length === 0 && (
                <div style={{
                  background: 'rgba(245, 158, 11, 0.08)',
                  border: '1px solid rgba(245, 158, 11, 0.25)',
                  borderRadius: '12px',
                  padding: '0.75rem',
                  fontSize: '0.8rem',
                  color: '#f59e0b',
                  marginTop: '1rem',
                  textAlign: 'left',
                  lineHeight: '1.4'
                }}>
                  <strong>⚠️ No audio detected:</strong> Screen sharing did not include system or tab audio. DeepGuard AI is performing video-only face deepfake inspections.
                </div>
              )}

              <button 
                className={`toggle-btn ${isDetecting ? 'active' : ''}`} 
                onClick={isDetecting ? stopScan : startCallScan}
              >
                {isDetecting ? "Stop Screen Share" : "Scan Video Call"}
              </button>
            </>
          )}

          {activeTab === 'upload' && (
            <div className="upload-panel">
              <h3 className="feature-title" style={{ marginBottom: '0.5rem' }}>Media Payload Upload</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: '0.5rem' }}>
                Upload a video or photo along with an audio file to run deepfake detection offline.
              </p>
              
              {isUploading ? (
                <div className="spinner-container">
                  <div className="loading-spinner"></div>
                  <div className="loading-text">Analyzing media elements...</div>
                </div>
              ) : (
                <>
                  <div className="upload-slots-grid">
                    {/* Face Media Upload Slot */}
                    <div className={`upload-slot ${faceFile ? 'has-file' : ''}`}>
                      <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                        <path d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zm0 16H5V5h14v14zm-5.04-6.71l-2.75 3.54-1.96-2.36L6.5 17h11l-3.54-4.71z"/>
                      </svg>
                      {faceFile ? (
                        <>
                          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>Face Media Selected</span>
                          <span className="file-name-display">{faceFile.name}</span>
                          <button 
                            className="clear-file-btn" 
                            onClick={(e) => { e.stopPropagation(); setFaceFile(null); }}
                          >
                            Remove File
                          </button>
                        </>
                      ) : (
                        <>
                          <span style={{ fontWeight: 700, fontSize: '0.9rem', color: '#fff' }}>Upload Face Media</span>
                          <span className="file-desc-text">Drag & drop or click to upload video/photo</span>
                        </>
                      )}
                      <input 
                        type="file" 
                        accept="image/*,video/*" 
                        onChange={(e) => {
                          if (e.target.files && e.target.files.length > 0) {
                            setFaceFile(e.target.files[0]);
                          }
                        }}
                      />
                    </div>

                    {/* Voice Media Upload Slot */}
                    <div className={`upload-slot ${voiceFile ? 'has-file' : ''}`}>
                      <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z"/>
                      </svg>
                      {voiceFile ? (
                        <>
                          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>Voice Media Selected</span>
                          <span className="file-name-display">{voiceFile.name}</span>
                          <button 
                            className="clear-file-btn" 
                            onClick={(e) => { e.stopPropagation(); setVoiceFile(null); }}
                          >
                            Remove File
                          </button>
                        </>
                      ) : (
                        <>
                          <span style={{ fontWeight: 700, fontSize: '0.9rem', color: '#fff' }}>Upload Voice Media</span>
                          <span className="file-desc-text">Drag & drop or click to upload audio file</span>
                        </>
                      )}
                      <input 
                        type="file" 
                        accept="audio/*" 
                        onChange={(e) => {
                          if (e.target.files && e.target.files.length > 0) {
                            setVoiceFile(e.target.files[0]);
                          }
                        }}
                      />
                    </div>
                  </div>

                  <button 
                    className="toggle-btn" 
                    onClick={handleUploadAnalysis}
                    disabled={!faceFile && !voiceFile}
                  >
                    Analyze Uploaded Media
                  </button>
                </>
              )}
            </div>
          )}
          
          <div className="status-details" style={{ marginTop: '1rem', whiteSpace: 'normal' }}>
            <strong>System Log:</strong> {statusLog} {(isPosting || isUploading) && <span style={{ color: 'var(--primary)', animation: 'pulse 1s infinite' }}>●</span>}
          </div>
        </section>

        {/* Right Panel: Unified Trust Score gauge centerpiece & modalities */}
        <section className="score-panel">
          <h3 className="feature-title" style={{ marginBottom: '1.5rem', width: '100%' }}>AI Authentication Analysis</h3>

          {/* SVG Circular Score Centerpiece */}
          <div className="gauge-container">
            <svg className="gauge-svg" viewBox="0 0 100 100">
              <circle className="gauge-bg" cx="50" cy="50" r={radius} />
              <circle 
                className="gauge-progress" 
                cx="50" 
                cy="50" 
                r={radius} 
                stroke={theme.color}
                strokeDasharray={circumference}
                strokeDashoffset={strokeOffset}
              />
            </svg>
            <div className="gauge-center-text">
              <span className="score-value">
                {trustScore !== null ? `${trustScore}` : "--"}
              </span>
              <span className="score-label">Trust Score</span>
            </div>
          </div>

          {classification && (
            <div className={`result-badge ${theme.class}`}>
              {classification}
            </div>
          )}

          {/* Dynamic Reason Explanation */}
          <div className="reason-box">
            {reason ? reason : "No metrics analyzed yet. Select a mode to calculate multi-modal verification."}
          </div>

          {/* Dual-Modality Breakdown */}
          <div className="modality-metrics">
            <div className="metric-card">
              <h4>
                <svg width="12" height="12" viewBox="0 0 24 24" fill="var(--primary)" style={{ verticalAlign: 'middle' }}>
                  <path d="M9 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0-6c1.1 0 2 .9 2 2s-.9 2-2 2-2-.9-2-2 .9-2 2-2zm0 8c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4zm-6 4c.22-.72 3.31-2 6-2 2.7 0 5.8 1.29 6 2H3zm13.5-8.08l1.42-1.42 1.41 1.41-1.41 1.42-1.42-1.41zM23 9h-2V7h2v2zm-3.08 5.08l-1.42 1.42-1.41-1.42 1.42-1.41 1.41 1.41z"/>
                </svg>
                Face Forgery
              </h4>
              {faceResult ? (
                <>
                  <div className="metric-classification">
                    {faceResult.classification === 'real' ? "Natural" : "Deepfake"}
                  </div>
                  <div className="metric-confidence">
                    {Math.round(faceResult.confidence * 100)}% Confidence
                  </div>
                </>
              ) : (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No data</div>
              )}
            </div>

            <div className="metric-card">
              <h4>
                <svg width="12" height="12" viewBox="0 0 24 24" fill="var(--secondary)" style={{ verticalAlign: 'middle' }}>
                  <path d="M12 3v10.55c-.59-.34-1.27-.55-2-.55-2.21 0-4 1.79-4 4s1.79 4 4 4 4-1.79 4-4V7h4V3h-6zm-2 16c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2z"/>
                </svg>
                Voice Clone
              </h4>
              {voiceResult ? (
                <>
                  <div className="metric-classification">
                    {voiceResult.classification === 'real voice' ? "Genuine" : "Cloned"}
                  </div>
                  <div className="metric-confidence">
                    {Math.round(voiceResult.confidence * 100)}% Confidence
                  </div>
                </>
              ) : (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No data</div>
              )}
            </div>
          </div>
        </section>
      </main>

      <footer>
        <p>DeepGuard AI &copy; 2026. Premium Security Solutions.</p>
      </footer>
    </div>
  );
}

export default App;

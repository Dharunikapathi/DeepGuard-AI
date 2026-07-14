# DeepGuard AI: Real-Time Multi-Modal Deepfake & Voice Spoofing Shield

DeepGuard AI is a real-time full-stack security dashboard designed to detect biometric identity fraud, specifically targeting facial deepfakes and synthetic/AI-cloned voices. It offers three inspection modalities: a real-time live webcam scanner, a video call screen share scanner, and an offline file upload panel.

---

## 🚀 Key Features

* **Multi-Modal Verification**: Analyzes both face frames and voice recordings simultaneously.
* **Inspect Modes**:
  1. **Live Biometric Scan**: Connects via WebRTC to stream camera frames and microphone signals (downsampled to 16kHz PCM WAV) in a continuous 5-second scanner loop.
  2. **Scan Video Call**: Accesses browser window/tab shares via `getDisplayMedia`. Automatically hooks into shared system/tab audio (if present) to detect voice cloning, falling back to video-only face deepfake inspections if no audio is captured.
  3. **Upload & Analyze File**: Allows users to drag and drop or select files (images/videos and audios) from their computer.
* **Client-Side Video Frame Extraction**: If a video is uploaded to the face panel, a custom Javascript player queries metadata, seeks to $1.0\text{s}$ (or middle of clip) to bypass black frames, crops the frame, and generates a JPEG blob directly in the browser.
* **Flexible Endpoint Routing**:
  * Uploading/Streaming face + voice: Queries combined endpoint `POST /api/detect-combined` with both payloads.
  * Streaming video call without audio: Queries combined endpoint `POST /api/detect-combined` without `audio_file`, trigger-calculating trust scores based exclusively on the face model.
  * Uploading face only: Queries image model `POST /api/detect` and calculates face trust scores.
  * Uploading voice only: Queries voice model `POST /api/detect-voice` and calculates voice trust scores.
* **Biometric Threat Level Gauge**: Displays a visual indicator centerpiece showing a Trust Score (0-100) dynamically color-coded based on classification thresholds:
  * **`Likely Real`** (Trust Score $\ge 75$): Emerald green theme.
  * **`Suspicious`** (Trust Score $40\text{--}74$): Neon yellow/orange theme.
  * **`Likely Fake`** (Trust Score $< 40$): Crimson red theme.
* **Plain-English Explanations**: Formulates a combined natural-sounding summary of individual classifier findings to explain the Trust Score to the user.

---

## 🛠️ Technology Stack

### Frontend Client
* **Framework**: React (v19) with TypeScript
* **Build System**: Vite
* **Styling**: Vanilla CSS with cyber-inspired layout, glassmorphism card backgrounds, and neon glow accents
* **Audio Capture**: Web Audio API (ScriptProcessorNode) for custom 16kHz WAV PCM encoding
* **Video Extractor**: HTML5 Video & Canvas 2D API for video frame cropping and extraction
* **Screen Capturing**: HTML5 Screen Capture API (`getDisplayMedia`)

### Backend Server
* **Framework**: FastAPI (Python 3.12)
* **Web Server**: Uvicorn
* **Audio Processing**: Librosa & Soundfile
* **Deep Learning Framework**: PyTorch & torchvision
* **Model Registry**: Hugging Face Hub (timm)

---

## 🧠 Model Architectures & Performance

### 1. Face Forgery Classifier
* **Architecture**: **XceptionNet** CNN
* **Processing**: Resizes incoming image frames to $299 \times 299$, converts to RGB, and normalizes using standard channel-wise scaling.
* **Validation Accuracy**: **`84.00%`**
* **Training Data**: Fine-tuned on simulated face manipulation proxy data (extracting facial regions and injecting blur, salt & pepper noise, and color distortions to simulate face swaps) due to public dataset hosting constraints.

### 2. Voice Spoofing Classifier
* **Architecture**: **ResNet18** CNN (ImageNet pretrained base)
* **Processing**: Computes a 128-band Mel-spectrogram from raw 16kHz audio waveforms, converts power to decibels, normalizes values to $[0, 1]$, resizes to a $224 \times 224$ matrix, and replicates across 3 channels to leverage ImageNet feature extraction.
* **Validation Accuracy**: **`96.67%`** (29/30 correct)
* **Training Data**: Trained on a streamed subset of the **ASVspoof 2019 Logical Access (LA)** benchmark dataset. Implements a multi-harmonic simulated vocal proxy generator as a local/offline fallback.

---

## 📦 Getting Started & Installation

### Prerequisite Dependencies
Make sure you have Node.js and Python 3.12+ installed on your machine.

### Backend Setup (Port 8001)
1. Navigate to the backend directory and activate the virtual environment:
   ```bash
   cd backend
   .\venv\Scripts\activate
   ```
2. Install the Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the FastAPI backend server on port 8001:
   ```bash
   python -m uvicorn app.main:app --reload --port 8001
   ```
   *Note: Port 8001 is used because port 8000 is occupied/blocked on Windows systems.*

### Frontend Setup (Port 5173)
1. Navigate to the frontend directory:
   ```bash
   cd ../frontend
   ```
2. Install the node packages:
   ```bash
   npm install
   ```
3. Launch the Vite development server:
   ```bash
   npm run dev
   ```
4. Open your browser and navigate to `http://localhost:5173/`. Ensure you grant camera and microphone permissions when clicking "Start Live Scan".

---

## ⚠️ Known Limitations

1. **Dataset Scales**: Fine-tuning utilized a relatively small training subset (e.g. 400 training samples for audio) to run efficiently on standard CPU-only environments.
2. **Face Forgery Proxy Data**: The facial deepfake model was trained on simulated distortion proxies (blur, salt & pepper noise, etc.) rather than true GAN/diffusion-based deepfakes due to hosting size constraints. As a result, the model may struggle to identify high-quality fully AI-generated images (e.g. from Gemini or Midjourney) and classify them as "real".
3. **Out-of-Distribution Speech**: The voice clone detector may show reduced confidence or false-positive spoofing classifications on real voices that deviate significantly from the training acoustics (e.g. distinct room acoustics, dynamic pitch profiles, or atypical voice registers).
4. **CPU Inference Latency**: Preloading models and calculating inference runs entirely on the host CPU. On lower-end systems, initial startup might take 10-15 seconds, and continuous loop uploads require 2-3 seconds to respond.

# DeepGuard AI Backend: Voice Clone Detection

This repository contains the backend service for **DeepGuard AI**, a system designed to detect AI deepfakes and security threats. This README describes the **Voice Clone Detection** feature.

---

## 🎙️ Feature Overview

The Voice Clone Detection system classifies uploaded audio files (WAV, MP3, etc.) as either:
* **`real voice` (bonafide)**: Natural human speech.
* **`cloned voice` (spoof)**: AI-generated or synthetic voice clones (e.g., from ElevenLabs, TTS engines, or voice conversion models).

Along with the classification, the backend returns a confidence score (from `0.0` to `1.0`).

---

## ⚙️ Model Architecture & Technical Details

1. **Audio Feature Extraction**: Uses the `librosa` library to load audio files and extract a 128-band Mel-spectrogram. The spectrogram values are scaled to decibels (dB), normalized to the range `[0, 1]`, and resized to a standard image size of $224 \times 224$ pixels.
2. **Classifier Model**: Built on a pretrained `resnet18` convolutional neural network (CNN) from the `timm` library. The 2D Mel-spectrogram is repeated across 3 channels to mimic an RGB image, allowing it to leverage ImageNet pre-trained feature extractors. The model's classification head is fine-tuned to classify the spectrogram representations.
3. **API Integration**: FastAPI provides the `/api/detect-voice` endpoint, which handles file uploads, decodes them via temporary disk storage to prevent memory overflow, runs the prediction pipeline on the CPU, and cleans up the files.

---

## 📊 Dataset & Training Process

The model is fine-tuned using:
* **Primary Dataset**: A balanced, streamed subset of the **ASVspoof 2019 Logical Access (LA)** benchmark dataset (`SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA` on Hugging Face).
* **Streaming Decoder**: To bypass the standard Hugging Face `datasets` audio decoding dependency on `torchcodec` (which is often unavailable on CPU/Windows platforms), the training script casts the audio column to raw bytes and decodes them in-memory using `soundfile` and `io.BytesIO`.

### ⚠️ Known Limitations & Proxy Fallback

Due to network and execution constraints in offline environments, the training script has a built-in fallback mechanism:
* **Proxy Fallback**: If Hugging Face is unreachable or the dataset fails to stream, the pipeline automatically generates synthetic multi-harmonic signals to act as proxy voice data.
  * *Real voice proxies* are simulated using a fundamental frequency $f_0 \in [150, 300]\text{ Hz}$ plus standard harmonics, modulated by a slow amplitude envelope to simulate speech syllables, and mixed with low white noise.
  * *Cloned voice proxies* add high-frequency robotic buzzes and synthesis artifacts ($4000\text{--}7000\text{ Hz}$ phase-distorted sine waves) to simulate vocoder/neural speech generator footprint noise.
* **Limitation**: While the proxy fallback ensures the codebase is fully runnable in offline environments, a model trained on these proxies will not generalize well to actual human recordings. It is highly recommended to run the training script in a connected environment to allow streaming the real ASVspoof dataset.

---

## 🚀 Running Training and the API

### Installation
Ensure you have all dependencies installed from the virtual environment:
```bash
cd backend
.\venv\Scripts\pip install -r requirements.txt
```

### Run Model Training/Fine-Tuning
To run the model training script and output model accuracy:
```bash
.\venv\Scripts\python.exe -m app.ml.train_audio
```

### Start the FastAPI Server
To launch the server locally:
```bash
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Upon startup, the server preloads the pre-trained weights from `backend/app/ml/best_audio_clone_detector.pth` and `best_xception.pth` locally, minimizing latency.

### Test Endpoint Verification
You can verify the running endpoint using our automated script:
```bash
.\venv\Scripts\python.exe path/to/scratch/test_audio_endpoint.py
```
This script generates mock WAV clips, posts them to `/api/detect-voice`, and outputs the JSON responses.

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import time
import io
from PIL import Image

# Import ML detectors
from app.ml.detector import get_detector
from app.ml.audio_detector import get_audio_detector

app = FastAPI(
    title="DeepGuard AI API",
    description="Backend API for DeepGuard AI full-stack application",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Preload detector on startup
@app.on_event("startup")
def startup_event():
    print("Preloading Deepfake detector...")
    try:
        import os
        base_dir = os.path.dirname(__file__)
        xception_path = os.path.join(base_dir, "ml", "best_xception.pth")
        get_detector(xception_path)
        print("Deepfake detector successfully preloaded!")
    except Exception as e:
        print(f"Warning: Deepfake detector failed to preload on startup: {e}")
        
    print("Preloading Voice Clone detector...")
    try:
        get_audio_detector()
        print("Voice Clone detector successfully preloaded!")
    except Exception as e:
        print(f"Warning: Voice Clone detector failed to preload on startup: {e}")

@app.get("/")
def read_root():
    return {
        "title": "DeepGuard AI API",
        "description": "Secure AI monitoring and response systems backend",
        "status": "online"
    }

@app.get("/api/test")
def read_test():
    return {
        "status": "healthy",
        "message": "Server is running",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

@app.post("/api/detect")
async def detect_deepfake(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
        
    try:
        # Read image bytes
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Run prediction
        detector = get_detector()
        prediction = detector.predict_image(image)
        
        return {
            "status": "success",
            "filename": file.filename,
            "classification": prediction["classification"],
            "confidence": prediction["confidence"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
        
@app.post("/api/detect-voice")
async def detect_voice_clone(file: UploadFile = File(...)):
    # Validate file type
    content_type = file.content_type or ""
    filename = file.filename or ""
    is_audio = (
        content_type.startswith("audio/") or
        any(filename.lower().endswith(ext) for ext in [".wav", ".mp3", ".ogg", ".flac", ".m4a"])
    )
    if not is_audio:
        raise HTTPException(status_code=400, detail="Uploaded file must be an audio file.")
        
    import tempfile
    import os
    import librosa
    import soundfile as sf
    
    try:
        # Read audio bytes
        contents = await file.read()
        
        try:
            # In-memory fast load to avoid Windows file locks
            y, native_sr = sf.read(io.BytesIO(contents))
            if len(y.shape) > 1:
                y = y.mean(axis=1)
            if native_sr != 16000:
                y = librosa.resample(y, orig_sr=native_sr, target_sr=16000)
            sr = 16000
        except Exception:
            # Fallback to NamedTemporaryFile
            ext = os.path.splitext(filename)[1] or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
                temp_file.write(contents)
                temp_file_path = temp_file.name
                
            try:
                # Load audio using librosa (16kHz mono is standard for our preprocess)
                y, sr = librosa.load(temp_file_path, sr=16000)
            finally:
                try:
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
                except Exception:
                    pass
                
        # Run prediction
        detector = get_audio_detector()
        prediction = detector.predict_audio(y, sr)
        
        return {
            "status": "success",
            "filename": filename,
            "classification": prediction["classification"],
            "confidence": prediction["confidence"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Voice clone detection error: {str(e)}")

@app.post("/api/detect-combined")
async def detect_combined(
    image_file: UploadFile = File(...),
    audio_file: Optional[UploadFile] = File(None)
):
    # Validate image file
    if not image_file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded image_file must be an image.")
        
    import tempfile
    import os
    import librosa
    
    try:
        # 1. Run image deepfake detection
        image_contents = await image_file.read()
        image = Image.open(io.BytesIO(image_contents)).convert("RGB")
        image_detector = get_detector()
        face_pred = image_detector.predict_image(image)
        
        # 2. Run voice clone detection if audio file provided
        voice_pred = None
        if audio_file is not None and audio_file.filename:
            audio_contents = await audio_file.read()
            audio_fn = audio_file.filename or ""
            # Validate audio format
            audio_ct = audio_file.content_type or ""
            is_audio = (
                audio_ct.startswith("audio/") or
                any(audio_fn.lower().endswith(ext) for ext in [".wav", ".mp3", ".ogg", ".flac", ".m4a"])
            )
            if is_audio:
                import soundfile as sf
                try:
                    # In-memory fast load to avoid Windows file locks
                    y, native_sr = sf.read(io.BytesIO(audio_contents))
                    if len(y.shape) > 1:
                        y = y.mean(axis=1)
                    if native_sr != 16000:
                        y = librosa.resample(y, orig_sr=native_sr, target_sr=16000)
                    sr = 16000
                except Exception:
                    # Fallback to NamedTemporaryFile
                    ext = os.path.splitext(audio_fn)[1] or ".wav"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
                        temp_file.write(audio_contents)
                        temp_file_path = temp_file.name
                        
                    try:
                        y, sr = librosa.load(temp_file_path, sr=16000)
                    finally:
                        try:
                            if os.path.exists(temp_file_path):
                                os.unlink(temp_file_path)
                        except Exception:
                            pass
                            
                audio_detector = get_audio_detector()
                voice_pred = audio_detector.predict_audio(y, sr)
        
        # 3. Calculate Trust Score
        # Face trust score in [0.0, 1.0]
        is_face_real = face_pred["classification"] == "real"
        face_trust = face_pred["confidence"] if is_face_real else 1.0 - face_pred["confidence"]
        
        # Voice trust score in [0.0, 1.0]
        if voice_pred is not None:
            is_voice_real = voice_pred["classification"] == "real voice"
            voice_trust = voice_pred["confidence"] if is_voice_real else 1.0 - voice_pred["confidence"]
            trust_score = 0.5 * face_trust + 0.5 * voice_trust
        else:
            is_voice_real = False
            voice_trust = 0.0
            trust_score = face_trust
            
        trust_percentage = round(trust_score * 100, 1)
        
        # Determine fusion label
        if trust_percentage >= 75.0:
            label = "Likely Real"
        elif trust_percentage >= 40.0:
            label = "Suspicious"
        else:
            label = "Likely Fake"
            
        # 4. Generate dynamic plain-English reason
        face_conf_pct = face_pred["confidence"] * 100
        
        if is_face_real:
            face_desc = f"Face appears natural ({face_conf_pct:.1f}% real)"
        else:
            face_desc = f"Face shows signs of deepfake manipulation ({face_conf_pct:.1f}% fake)"
            
        if voice_pred is not None:
            voice_conf_pct = voice_pred["confidence"] * 100
            if is_voice_real:
                voice_desc = f"voice appears natural ({voice_conf_pct:.1f}% real)"
            else:
                voice_desc = f"voice shows signs of cloning ({voice_conf_pct:.1f}% cloned)"
                
            if is_face_real == is_voice_real:
                connector = "and"
            else:
                connector = "but"
                
            reason = f"{face_desc} {connector} {voice_desc} - flagged as {label}."
        else:
            reason = f"{face_desc} (no audio detected - video-only analysis) - flagged as {label}."
        
        return {
            "status": "success",
            "image_filename": image_file.filename,
            "audio_filename": audio_file.filename if audio_file else None,
            "face_result": face_pred,
            "voice_result": voice_pred,
            "trust_score": trust_percentage,
            "classification": label,
            "reason": reason
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Combined detection error: {str(e)}")



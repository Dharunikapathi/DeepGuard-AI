import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import librosa
import timm

class AudioCloneDetector:
    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = 2
        
        # Load pretrained resnet18 from timm
        print("Initializing ResNet18 model for audio classification...")
        self.model = timm.create_model("resnet18", pretrained=True)
        # Replace fully connected layer for binary classification (0: real voice, 1: cloned voice)
        self.model.fc = nn.Linear(self.model.fc.in_features, self.num_classes)
        
        # Load fine-tuned weights if path is provided or if default checkpoint exists
        if not model_path:
            local_pth = os.path.join(os.path.dirname(__file__), "best_audio_clone_detector.pth")
            if os.path.exists(local_pth):
                model_path = local_pth
                
        if model_path and os.path.exists(model_path):
            print(f"Loading fine-tuned audio weights from {model_path} onto {self.device}...")
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print("Successfully loaded fine-tuned audio weights!")
            except Exception as e:
                print(f"Warning: Failed to load weights from {model_path}: {e}")
        else:
            print("Warning: No fine-tuned checkpoint found. Model will use default weights.")
            
        self.model.to(self.device)
        self.model.eval()
        
        # ImageNet normalization for fine-tuning pretrained CNN
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        # Output labels mapping
        self.labels = ["real voice", "cloned voice"]

    def preprocess_audio(self, y: np.ndarray, sr: int = 16000) -> torch.Tensor:
        """
        Converts a raw 1D audio waveform into a normalized 3-channel Mel-spectrogram tensor.
        """
        # Ensure we have a minimum duration (pad with zeros if too short)
        min_length = sr  # at least 1 second
        if len(y) < min_length:
            y = np.pad(y, (0, min_length - len(y)), mode='constant')

        # 1. Compute Mel spectrogram
        # Standard settings: n_mels=128, fmax=8000
        mel_spec = librosa.feature.melspectrogram(
            y=y, 
            sr=sr, 
            n_fft=1024, 
            hop_length=512, 
            n_mels=128, 
            fmax=8000
        )
        
        # 2. Convert to decibel scale
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # 3. Normalize to [0, 1] range
        mel_db_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)
        
        # 4. Convert to torch tensor: shape (1, 1, 128, T)
        spec_tensor = torch.tensor(mel_db_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # 5. Resize to (224, 224) using bilinear interpolation to fit ResNet-18 expectations
        resized_tensor = F.interpolate(
            spec_tensor, 
            size=(224, 224), 
            mode='bilinear', 
            align_corners=False
        )
        
        # 6. Replicate to 3 channels: shape (3, 224, 224)
        resized_tensor = resized_tensor.squeeze(0).squeeze(0)  # shape (224, 224)
        input_tensor = torch.stack([resized_tensor, resized_tensor, resized_tensor], dim=0)
        
        # 7. Apply ImageNet normalization
        input_tensor = self.normalize(input_tensor)
        
        return input_tensor.unsqueeze(0)  # shape (1, 3, 224, 224)

    def predict_audio(self, y: np.ndarray, sr: int = 16000):
        """
        Predicts whether the given audio array is "real voice" or "cloned voice"
        with confidence scores.
        """
        input_tensor = self.preprocess_audio(y, sr).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, idx = torch.max(probs, dim=1)
            
        return {
            "classification": self.labels[idx.item()],
            "confidence": float(confidence.item())
        }

# Global audio detector instance
_audio_detector = None

def get_audio_detector(model_path: str = None) -> AudioCloneDetector:
    global _audio_detector
    if _audio_detector is None:
        _audio_detector = AudioCloneDetector(model_path)
    return _audio_detector

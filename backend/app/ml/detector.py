import os
import torch
from torchvision import transforms
from PIL import Image
from huggingface_hub import hf_hub_download
from app.ml.xception import Xception

class DeepfakeDetector:
    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = 2
        self.model = Xception(num_classes=self.num_classes)
        
        if not model_path:
            print("Downloading pretrained Xception deepfake weights from HuggingFace...")
            try:
                model_path = hf_hub_download(
                    repo_id="RamadhanZome/deepfake-xception",
                    filename="best_xception.pth"
                )
            except Exception as e:
                print(f"Error downloading from HF: {e}")
                # Fallback to local check
                local_pth = os.path.join(os.path.dirname(__file__), "best_xception.pth")
                if os.path.exists(local_pth):
                    model_path = local_pth
                else:
                    raise e
            
        print(f"Loading weights from {model_path} onto {self.device}...")
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing normalization matching training exactly
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.labels = ["fake", "real"]
        
    def predict_image(self, image: Image.Image):
        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, idx = torch.max(probs, dim=1)
            
        return {
            "classification": self.labels[idx.item()],
            "confidence": float(confidence.item())
        }

# Global detector instance
_detector = None

def get_detector(model_path: str = None):
    global _detector
    if _detector is None:
        _detector = DeepfakeDetector(model_path)
    return _detector

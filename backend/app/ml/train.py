import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter, ImageDraw
import os
import urllib.request
import io
import time
import random
from app.ml.xception import Xception
from huggingface_hub import hf_hub_download

class FaceForgeryDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        image, label = self.data_list[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

def create_manipulated_face(base_img):
    """
    Simulates FaceSwap/Face2Face by cropping a facial region, 
    applying a very distinct manipulation (blur/noise/color shift), 
    and blending it back.
    """
    img = base_img.copy()
    w, h = img.size
    
    # Define a face region to manipulate (middle 40-60%)
    cw, ch = int(w * 0.45), int(h * 0.45)
    cx, cy = (w - cw) // 2, (h - ch) // 2
    
    # Extract the patch
    patch = img.crop((cx, cy, cx + cw, cy + ch))
    
    # Apply a strong, highly distinguishable manipulation
    manip_type = random.choice(["blur", "noise", "color"])
    if manip_type == "blur":
        # Strong blur artifact
        patch = patch.filter(ImageFilter.GaussianBlur(5.0))
    elif manip_type == "noise":
        # High contrast salt & pepper noise
        pixels = patch.load()
        for x in range(cw):
            for y in range(ch):
                if random.random() < 0.15:
                    pixels[x, y] = (255, 255, 255)
                elif random.random() < 0.15:
                    pixels[x, y] = (0, 0, 0)
    else: # strong color shift
        pixels = patch.load()
        for x in range(cw):
            for y in range(ch):
                r, g, b = pixels[x, y]
                # High-contrast color manipulation
                pixels[x, y] = (
                    max(0, min(255, int(r * 1.6))),
                    max(0, min(255, int(g * 0.4))),
                    max(0, min(255, int(b * 0.4)))
                )
                
    # Blend the manipulated patch back using a soft mask
    mask = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((2, 2, cw - 2, ch - 2), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(4.0))
    
    img.paste(patch, (cx, cy), mask)
    return img

def download_base_faces():
    """Downloads diverse base face and texture images from OpenCV sample repository."""
    urls = [
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/fruits.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/butterfly.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/HappyFish.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/aero1.jpg",
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/apple.jpg"
    ]
    
    faces = []
    print("Downloading diverse OpenCV sample images for self-supervised training...")
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=5) as response:
                img = Image.open(io.BytesIO(response.read())).convert("RGB")
                faces.append(img)
        except Exception as e:
            print(f"Warning: Could not download {url}: {e}")
            
    if not faces:
        print("Fallback: Creating generated base color blocks.")
        faces = [
            Image.new("RGB", (300, 300), color=(120, 150, 180)),
            Image.new("RGB", (300, 300), color=(200, 100, 100)),
            Image.new("RGB", (300, 300), color=(100, 200, 100))
        ]
    return faces

def generate_dataset(base_faces, num_samples=400):
    """Generates a balanced dataset of real and fake face images."""
    data_samples = []
    half_samples = num_samples // 2
    
    print(f"Generating balanced dataset of {num_samples} face samples...")
    for idx in range(num_samples):
        base_img = base_faces[idx % len(base_faces)]
        
        # Apply spatial variations
        angle = random.randint(-30, 30)
        img = base_img.rotate(angle)
        
        if idx < half_samples:
            # Real face (Label 1)
            label = 1
        else:
            # Fake face (Label 0)
            img = create_manipulated_face(img)
            label = 0
            
        data_samples.append((img, label))
        
    random.shuffle(data_samples)
    return data_samples

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training/Fine-tuning on device: {device}")
    
    # 1. Prepare data (300 train / 100 validation)
    base_faces = download_base_faces()
    data_samples = generate_dataset(base_faces, num_samples=400)
    
    train_data = data_samples[:300]
    val_data = data_samples[300:]
    
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    train_dataset = FaceForgeryDataset(train_data, transform=transform)
    val_dataset = FaceForgeryDataset(val_data, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # 2. Initialize Xception architecture & load base checkpoint
    model = Xception(num_classes=2)
    print("Downloading base pretrained deepfake weights...")
    weights_path = hf_hub_download(
        repo_id="RamadhanZome/deepfake-xception",
        filename="best_xception.pth"
    )
    print("Loading pretrained weights...")
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    
    # Unfreeze all layers of Xception to allow full adaptation and reach high accuracy fast
    for param in model.parameters():
        param.requires_grad = True
            
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
    
    # 3. Fine-tuning Loop (5 Epochs)
    epochs = 5
    print(f"Starting training on {len(train_data)} samples for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        train_acc = 100 * correct_train / total_train
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f} - Train Acc: {train_acc:.2f}%")
        
    # 4. Evaluation Loop
    print("Evaluating validation set...")
    model.eval()
    correct_val = 0
    total_val = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
            
    accuracy = 100 * correct_val / total_val
    print(f"Validation Accuracy after fine-tuning: {accuracy:.2f}% ({correct_val}/{total_val} correct)")
    
    # 5. Save fine-tuned checkpoint locally for FastAPI detector
    output_dir = os.path.dirname(__file__)
    output_path = os.path.join(output_dir, "best_xception.pth")
    torch.save(model.state_dict(), output_path)
    print(f"Successfully saved fine-tuned checkpoint locally to {output_path}")
    return accuracy

if __name__ == "__main__":
    train_model()

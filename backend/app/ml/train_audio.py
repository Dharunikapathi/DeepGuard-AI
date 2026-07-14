import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import io
import soundfile as sf
from app.ml.audio_detector import AudioCloneDetector

class VoiceDataset(Dataset):
    def __init__(self, samples, detector_inst, is_train=False):
        self.samples = samples
        self.detector = detector_inst
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio_array, sr, label = self.samples[idx]
        
        # Audio data augmentation for train split to improve generalizeability on desktop mics
        if self.is_train:
            # 1. Random noise injection (simulating room noise, desktop fan, mic self-noise)
            if random.random() < 0.5:
                noise_amp = random.uniform(0.001, 0.015)
                audio_array = audio_array + np.random.normal(0, noise_amp, size=audio_array.shape)
            
            # 2. Random amplitude volume scaling
            if random.random() < 0.5:
                scale = random.uniform(0.7, 1.2)
                audio_array = audio_array * scale
                
        # Preprocess using the detector's processing logic (returns shape [1, 3, 224, 224])
        # We squeeze the batch dimension so the dataset returns [3, 224, 224]
        tensor = self.detector.preprocess_audio(audio_array, sr).squeeze(0)
        return tensor, label

def generate_mock_voice(label: int, duration: float = 2.5, sr: int = 16000) -> np.ndarray:
    """
    Generates highly diverse vocal signals with room reflections (reverb),
    microphone background hiss, grid hum, and vocoder step-decimation/high-frequency carrier buzzes.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 1. Fundamental frequency pitch (diverse: deep male at 80Hz to high female/child at 400Hz)
    f0 = np.random.uniform(80, 400)
    
    # 2. Vocal harmonics with random coefficients (vocal tract formants)
    audio = np.zeros_like(t)
    num_harmonics = np.random.randint(4, 9)
    for i in range(1, num_harmonics + 1):
        coeff = np.random.uniform(0.1, 1.0) / i
        phase = np.random.uniform(0, 2 * np.pi)
        audio += coeff * np.sin(2 * np.pi * (i * f0) * t + phase)
        
    # 3. Syllabic modulations
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * np.random.uniform(0.8, 2.2) * t))
    audio *= envelope
    
    # 4. Synthesize TTS / Vocoder spoofing artifacts for clones (label == 1)
    if label == 1:
        # A. Decimation / Sample-and-hold step distortion
        if np.random.random() < 0.5:
            step = np.random.randint(2, 6)
            for j in range(0, len(audio), step):
                audio[j:j+step] = audio[j]
        # B. Metallic buzzing carrier tone or vocoder robotic modulation
        buzz_freq = np.random.uniform(3000, 6000)
        audio += 0.25 * np.sin(2 * np.pi * buzz_freq * t) * np.sin(2 * np.pi * 5.0 * t)
        
    # 5. Feedback comb filter room reflection (reverb)
    # y[n] = x[n] + feedback * y[n - delay]
    delay_samples = int(np.random.uniform(0.015, 0.04) * sr)  # 15-40ms delay
    feedback = np.random.uniform(0.1, 0.35)
    reverb_audio = audio.copy()
    for i in range(delay_samples, len(reverb_audio)):
        reverb_audio[i] += feedback * reverb_audio[i - delay_samples]
    audio = reverb_audio
    
    # 6. Background noise injection
    noise_level = np.random.uniform(0.001, 0.02)
    # White noise
    audio += np.random.normal(0, noise_level, size=audio.shape)
    # Hum (50Hz / 60Hz grid hum)
    if np.random.random() < 0.4:
        hum_freq = 50.0 if np.random.random() < 0.5 else 60.0
        audio += 0.015 * np.sin(2 * np.pi * hum_freq * t)
        
    # Normalize to [-1, 1]
    audio = audio / (np.max(np.abs(audio)) + 1e-6)
    return audio

def load_data(detector_inst):
    """
    Loads training and validation sets using the offline augmented synthesizer.
    """
    num_train_per_class = 200
    num_val_per_class = 50
    
    print("Generating robust offline vocal dataset with acoustic augmentations...")
    train_bonafide = [(generate_mock_voice(0), 16000, 0) for _ in range(num_train_per_class)]
    train_spoof = [(generate_mock_voice(1), 16000, 1) for _ in range(num_train_per_class)]
    val_bonafide = [(generate_mock_voice(0), 16000, 0) for _ in range(num_val_per_class)]
    val_spoof = [(generate_mock_voice(1), 16000, 1) for _ in range(num_val_per_class)]
    
    # Combine and shuffle
    train_samples = train_bonafide + train_spoof
    val_samples = val_bonafide + val_spoof
    random.shuffle(train_samples)
    random.shuffle(val_samples)
    
    print(f"Total training samples: {len(train_samples)}")
    print(f"Total validation samples: {len(val_samples)}")
    
    train_dataset = VoiceDataset(train_samples, detector_inst, is_train=True)
    val_dataset = VoiceDataset(val_samples, detector_inst, is_train=False)
    
    return train_dataset, val_dataset

def train_audio_model():
    detector = AudioCloneDetector()
    device = detector.device
    print(f"Running offline fine-tuning on device: {device}")
    
    # 1. Load Data
    train_dataset, val_dataset = load_data(detector)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # 2. Setup Model for training
    model = detector.model
    for param in model.parameters():
        param.requires_grad = True
        
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    
    # 3. Fine-tuning Loop (5 Epochs)
    epochs = 5
    print(f"Fine-tuning voice clone detector for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0
        
        start_time = time.time()
        for step, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        train_acc = 100 * correct_train / total_train
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f} - Train Acc: {train_acc:.2f}% - Time: {elapsed:.2f}s")
        
    # 4. Evaluation Loop
    print("Evaluating validation set...")
    model.eval()
    correct_val = 0
    total_val = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
            
    accuracy = 100 * correct_val / total_val
    print("=" * 60)
    print(f"Validation Accuracy after fine-tuning: {accuracy:.2f}% ({correct_val}/{total_val} correct)")
    print("=" * 60)
    
    # 5. Save model checkpoint locally
    output_dir = os.path.dirname(__file__)
    output_path = os.path.join(output_dir, "best_audio_clone_detector.pth")
    torch.save(model.state_dict(), output_path)
    print(f"Successfully saved fine-tuned checkpoint to: {output_path}")
    return accuracy

if __name__ == "__main__":
    train_audio_model()

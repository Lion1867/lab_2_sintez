import librosa
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional
from feature_extractor import AudioFeatureExtractor

class AudioDataset(Dataset):
    
    def __init__(self, 
                 file_paths: List[str],
                 labels: List[int],
                 sr=22050,
                 duration=5.0,
                 n_mfcc=13,
                 include_delta=True,
                 augment=False):
        
        self.file_paths = file_paths
        self.labels = labels
        self.sr = sr
        self.duration = duration
        self.n_mfcc = n_mfcc
        self.include_delta = include_delta
        self.augment = augment
        
        self.extractor = AudioFeatureExtractor(
            sr=sr, n_mfcc=n_mfcc, n_mels=128, fmax=8000
        )
        
        self.target_frames = int(sr * duration / 512)
    
    def __len__(self):
        return len(self.file_paths)
    
    def _augment(self, y: np.ndarray) -> np.ndarray:
        if np.random.random() < 0.5:
            noise_level = np.random.uniform(0.001, 0.01)
            noise = np.random.randn(len(y)) * noise_level
            y = y + noise
        
        if np.random.random() < 0.5:
            rate = np.random.uniform(0.9, 1.1)
            y = librosa.effects.time_stretch(y, rate=rate)
        
        if np.random.random() < 0.5:
            steps = np.random.uniform(-2, 2)
            y = librosa.effects.pitch_shift(y, sr=self.sr, n_steps=steps)
        
        return y
    
    def _pad_or_trim(self, y: np.ndarray) -> np.ndarray:
        target_samples = int(self.sr * self.duration)
        
        if len(y) < target_samples:
            pad_width = target_samples - len(y)
            y = np.pad(y, (0, pad_width), mode='constant')
        else:
            y = y[:target_samples]
        
        return y
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        y = self.extractor.load_audio(self.file_paths[idx], duration=self.duration)
        
        if self.augment:
            y = self._augment(y)
        
        y = self._pad_or_trim(y)
        
        features = self.extractor.extract_mfcc(y, include_delta=self.include_delta)
        features = self.extractor.normalize(features)
        features = torch.FloatTensor(features)
        label = torch.LongTensor([self.labels[idx]])[0]
        
        return features, label


def create_dataloader(file_paths: List[str], 
                      labels: List[int],
                      batch_size=32,
                      shuffle=True,
                      augment=False,
                      num_workers=0):
    
    dataset = AudioDataset(
        file_paths=file_paths,
        labels=labels,
        augment=augment
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader
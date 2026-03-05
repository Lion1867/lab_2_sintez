import librosa
import numpy as np
from typing import Optional

class AudioFeatureExtractor:
    
    def __init__(self, sr=22050, n_fft=2048, hop_length=512, 
                 n_mels=128, fmax=8000, n_mfcc=13):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmax = fmax
        self.n_mfcc = n_mfcc
    
    def load_audio(self, path: str, duration: Optional[float] = None) -> np.ndarray:
        y, sr = librosa.load(path, duration=duration, sr=self.sr)
        return y
    
    def extract_log_mel(self, y: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, 
            hop_length=self.hop_length, n_mels=self.n_mels, fmax=self.fmax
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)
        return log_mel
    
    def extract_mfcc(self, y: np.ndarray, include_delta: bool = False) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=y, sr=self.sr, n_mfcc=self.n_mfcc, 
            n_mels=self.n_mels, fmax=self.fmax, 
            hop_length=self.hop_length
        )
        
        if include_delta:
            delta = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            mfcc = np.vstack([mfcc, delta, delta2])
        
        return mfcc
    
    def extract_delta(self, features: np.ndarray, order: int = 1) -> np.ndarray:
        return librosa.feature.delta(features, order=order)
    
    def normalize(self, features: np.ndarray, axis: int = 1) -> np.ndarray:
        mean = np.mean(features, axis=axis, keepdims=True)
        std = np.std(features, axis=axis, keepdims=True) + 1e-8
        return (features - mean) / std
    
    def pad_or_trim(self, features: np.ndarray, target_length: int, axis: int = 1) -> np.ndarray:
        current_length = features.shape[axis]
        
        if current_length < target_length:
            pad_width = [(0, 0)] * features.ndim
            pad_width[axis] = (0, target_length - current_length)
            return np.pad(features, pad_width, mode='constant')
        else:
            return np.take(features, indices=range(target_length), axis=axis)
    
    def extract_all(self, y: np.ndarray, include_delta: bool = False, 
                    normalize: bool = True, target_length: Optional[int] = None) -> dict:
        
        log_mel = self.extract_log_mel(y)
        mfcc = self.extract_mfcc(y, include_delta=include_delta)
        
        result = {
            'log_mel': log_mel,
            'mfcc': mfcc,
            'shape_log_mel': log_mel.shape,
            'shape_mfcc': mfcc.shape
        }
        
        if normalize:
            result['log_mel_norm'] = self.normalize(log_mel)
            result['mfcc_norm'] = self.normalize(mfcc)
        
        if target_length:
            result['log_mel_padded'] = self.pad_or_trim(log_mel, target_length)
            result['mfcc_padded'] = self.pad_or_trim(mfcc, target_length)
        
        return result
import librosa
import numpy as np
import torch

# Mel spectrogram parameters (must match Preprocessing/wavToMelSpectrogram.py)
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
TARGET_WIDTH = 87  # time steps expected by the encoder


def audio_to_mel_db(y, sr):
    """Waveform -> log-mel spectrogram in dB (shape: N_MELS x time)."""
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    return librosa.power_to_db(S, ref=np.max)


def _fit_width(spectrogram, target_width=TARGET_WIDTH):
    current_width = spectrogram.shape[1]
    if current_width > target_width:
        return spectrogram[:, :target_width]
    if current_width < target_width:
        pad_width = target_width - current_width
        silence_value = spectrogram.min()
        return np.pad(
            spectrogram,
            ((0, 0), (0, pad_width)),
            mode="constant",
            constant_values=silence_value,
        )
    return spectrogram


def mel_db_to_tensor(spectrogram):
    """Crop/pad + per-sample min-max normalize -> (1, 1, N_MELS, TARGET_WIDTH) tensor."""
    spectrogram = _fit_width(spectrogram)
    tensor = torch.tensor(spectrogram, dtype=torch.float32)

    min_val = tensor.min()
    max_val = tensor.max()
    if max_val - min_val > 0:
        tensor = (tensor - min_val) / (max_val - min_val)

    return tensor.unsqueeze(0).unsqueeze(0)


def wav_bytes_to_tensor(data):
    """Raw WAV/audio bytes -> normalized model input tensor."""
    y, sr = librosa.load(io.BytesIO(data), sr=None)
    return mel_db_to_tensor(audio_to_mel_db(y, sr))


def wav_path_to_tensor(path):
    """Audio file on disk -> normalized model input tensor."""
    y, sr = librosa.load(path, sr=None)
    return mel_db_to_tensor(audio_to_mel_db(y, sr))

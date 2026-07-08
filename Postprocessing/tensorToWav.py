import io
import os

import librosa
import matplotlib
matplotlib.use("Agg")  # headless: safe for web server / no display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# Audio reconstruction constants (must match the preprocessing pipeline)
SAMPLE_RATE = 22050
HOP_LENGTH = 512
N_FFT = 2048
GRIFFIN_LIM_ITERS = 128


def mel_tensor_to_numpy(tensor):
    """Extract the (n_mels, time) spectrogram from a (1, 1, H, W) model tensor."""
    return tensor.detach().cpu().numpy()[0, 0, :, :]


def mel_to_audio(np_spectrogram, n_iter=GRIFFIN_LIM_ITERS):
    """Convert a normalized [0, 1] mel spectrogram back to a mono waveform.

    The decoder outputs values in [0, 1] (Sigmoid). We map them back to the
    dB range used during preprocessing, invert to power, then run Griffin-Lim.
    """
    # Map [0, 1] -> [-80, 0] dB
    db = (np_spectrogram * 80.0) - 80.0
    power = librosa.db_to_power(db)

    audio = librosa.feature.inverse.mel_to_audio(
        power,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_iter=n_iter,
    )

    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.95
    return audio


def mel_tensor_to_wav_bytes(tensor, n_iter=GRIFFIN_LIM_ITERS):
    """Return WAV file bytes for a decoded mel tensor (no disk I/O)."""
    np_spectrogram = mel_tensor_to_numpy(tensor)
    audio = mel_to_audio(np_spectrogram, n_iter=n_iter)
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def mel_tensor_to_png_bytes(tensor):
    """Return a PNG rendering of the decoded mel spectrogram (no disk I/O)."""
    np_spectrogram = mel_tensor_to_numpy(tensor)
    fig = plt.figure(figsize=(5, 3))
    plt.imshow(np_spectrogram, aspect="auto", origin="lower", cmap="magma")
    plt.axis("off")
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return buf.getvalue()


def tensor_to_wav(tensor, filename_output):
    """Backwards-compatible helper: save spectrogram PNG + reconstructed WAV to disk."""
    np_spectrogram = mel_tensor_to_numpy(tensor)

    out_dir = "./validation_samples"
    os.makedirs(out_dir, exist_ok=True)

    image_filename = filename_output.replace(".wav", ".png")
    image_path = os.path.join(out_dir, image_filename)

    plt.figure(figsize=(10, 4))
    plt.imshow(np_spectrogram, aspect="auto", origin="lower", cmap="magma")
    plt.colorbar(format="%+2.0f")
    plt.title(f"Spectrogram: {filename_output}")
    plt.tight_layout()
    plt.savefig(image_path)
    plt.close()

    audio = mel_to_audio(np_spectrogram)
    full_path = os.path.join(out_dir, filename_output)
    sf.write(full_path, audio, SAMPLE_RATE, subtype="FLOAT")
    print(f"Audio saved: {full_path}")

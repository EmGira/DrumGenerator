
import base64
import io
import os
import threading
import zipfile

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from sklearn.decomposition import PCA
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from Models.VAE import VAE
from Models.Discriminator import Discriminator
from Postprocessing.tensorToWav import mel_tensor_to_png_bytes, mel_tensor_to_wav_bytes
from Utils.preprocess import wav_bytes_to_tensor


DEFAULT_CHECKPOINT = "Checkpoints/vae_best.pth"
TRAINED_CHECKPOINT = "Checkpoints/vae_uploaded.pth"
LATENT_DIM = 64
AUDIO_EXTS = (".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3")
UI_GRIFFIN_ITERS = 64  
NAV_RANGE = 3.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB uploads


_lock = threading.Lock()

STATE = {
    "checkpoint": None,     # which weights are loaded
    "tensors": None,        # (N, 1, 128, 87) uploaded dataset tensors
    "names": [],            # file names
    "mus": None,            # (N, 64) latent means
    "pca": None,            # fitted PCA(2)
    "coords": None,         # (N, 2) projected points
}

TRAIN = {"running": False, "epoch": 0, "total": 0, "message": "idle"}

vae = VAE().to(DEVICE)


def load_checkpoint(path):
    vae.load_state_dict(torch.load(path, map_location=DEVICE))
    vae.eval()
    STATE["checkpoint"] = path


# Load pretrained weights if available
if os.path.exists(TRAINED_CHECKPOINT):
    load_checkpoint(TRAINED_CHECKPOINT)
elif os.path.exists(DEFAULT_CHECKPOINT):
    load_checkpoint(DEFAULT_CHECKPOINT)



def _iter_uploaded_files(files):

    for storage in files:
        fname = storage.filename or ""
        data = storage.read()
        lower = fname.lower()
        if lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        if info.filename.lower().endswith(AUDIO_EXTS):
                            yield os.path.basename(info.filename), zf.read(info)
            except zipfile.BadZipFile:
                continue
        elif lower.endswith(AUDIO_EXTS):
            yield os.path.basename(fname), data


def _embed(tensors):
  
    mus = []
    vae.eval()
    with torch.no_grad():
        for t in tensors:
            mu, _ = vae.encoder(t.unsqueeze(0).to(DEVICE))
            mus.append(mu.cpu().numpy()[0])
    return np.asarray(mus, dtype=np.float32)


def _fit_projection():
   
    tensors = STATE["tensors"]
    mus = _embed(tensors)
    STATE["mus"] = mus

    n = len(mus)
    if n >= 2:
        pca = PCA(n_components=2).fit(mus)
        coords = pca.transform(mus)
        explained = pca.explained_variance_ratio_[:2]
    else:
    
        pca = None
        coords = np.zeros((n, 2), dtype=np.float32)
        explained = np.array([0.0, 0.0])

    STATE["pca"] = pca
    STATE["coords"] = coords
    return coords, explained


def _dataset_payload(explained):
    coords = STATE["coords"]
    xs, ys = coords[:, 0].tolist(), coords[:, 1].tolist()
    if len(coords) >= 2:
   
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        xmin = min(float(min(xs)), cx - NAV_RANGE)
        xmax = max(float(max(xs)), cx + NAV_RANGE)
        ymin = min(float(min(ys)), cy - NAV_RANGE)
        ymax = max(float(max(ys)), cy + NAV_RANGE)
    else:
        xmin, xmax, ymin, ymax = -NAV_RANGE, NAV_RANGE, -NAV_RANGE, NAV_RANGE
    return {
        "points": [
            {"x": x, "y": y, "name": name}
            for x, y, name in zip(xs, ys, STATE["names"])
        ],
        "bounds": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
        "explained": [float(e) for e in explained],
        "count": len(coords),
        "checkpoint": os.path.basename(STATE["checkpoint"]) if STATE["checkpoint"] else None,
    }


def _decode_latent(z_np):

    z = torch.tensor(z_np.reshape(1, LATENT_DIM), dtype=torch.float32).to(DEVICE)
    vae.eval()
    with torch.no_grad():
        spec = vae.decoder(z)
    wav_b64 = base64.b64encode(mel_tensor_to_wav_bytes(spec, n_iter=UI_GRIFFIN_ITERS)).decode()
    png_b64 = base64.b64encode(mel_tensor_to_png_bytes(spec)).decode()
    return {"wav": wav_b64, "png": png_b64}



@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    return jsonify({
        "model_loaded": STATE["checkpoint"] is not None,
        "checkpoint": os.path.basename(STATE["checkpoint"]) if STATE["checkpoint"] else None,
        "has_dataset": STATE["tensors"] is not None,
        "count": 0 if STATE["tensors"] is None else len(STATE["tensors"]),
        "device": str(DEVICE),
        "training": TRAIN,
    })


@app.route("/upload", methods=["POST"])
def upload():
    if STATE["checkpoint"] is None:
        return jsonify({"error": "No model checkpoint loaded. Add weights to Checkpoints/ or train a model first."}), 400

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files received."}), 400

    tensors, names, errors = [], [], []
    for name, data in _iter_uploaded_files(files):
        try:
            tensors.append(wav_bytes_to_tensor(data)[0])  # (1, 128, 87)
            names.append(name)
        except Exception as exc: 
            errors.append(f"{name}: {exc}")

    if not tensors:
        return jsonify({"error": "No valid audio files found.", "details": errors}), 400

    with _lock:
        STATE["tensors"] = torch.stack(tensors)
        STATE["names"] = names
        _, explained = _fit_projection()

    payload = _dataset_payload(explained)
    payload["skipped"] = errors
    return jsonify(payload)


@app.route("/sample", methods=["POST"])
def sample():
    if STATE["checkpoint"] is None:
        return jsonify({"error": "No model loaded."}), 400
    body = request.get_json(force=True)

    if "z" in body:  
        z = np.asarray(body["z"], dtype=np.float32)
    else:         
        x, y = float(body["x"]), float(body["y"])
        pca = STATE["pca"]
        if pca is None:
            return jsonify({"error": "Upload a dataset (2+ samples) to build a latent map first."}), 400
        z = pca.inverse_transform(np.array([[x, y]], dtype=np.float32))[0]

    return jsonify(_decode_latent(z))


@app.route("/random", methods=["POST"])
def random_sample():
    if STATE["checkpoint"] is None:
        return jsonify({"error": "No model loaded."}), 400
    z = np.random.randn(LATENT_DIM).astype(np.float32)
    return jsonify(_decode_latent(z))



def _train_worker(tensors, epochs):
    adv_weight, recon_weight, kl_weight = 100.0, 1.0, 0.05
    local_vae = VAE().to(DEVICE)
    # Warm-start from loaded weights when possible.
    if STATE["checkpoint"] and os.path.exists(STATE["checkpoint"]):
        local_vae.load_state_dict(torch.load(STATE["checkpoint"], map_location=DEVICE))
    discriminator = Discriminator().to(DEVICE)

    opt_vae = optim.Adam(local_vae.parameters(), lr=0.0003)
    opt_d = optim.Adam(discriminator.parameters(), lr=0.0003)
    recon_loss_fn = nn.MSELoss()
    adv_loss_fn = nn.BCELoss()

    loader = DataLoader(TensorDataset(tensors), batch_size=min(32, len(tensors)), shuffle=True)
    best = float("inf")

    try:
        for epoch in range(epochs):
            local_vae.train()
            discriminator.train()
            for (batch,) in loader:
                batch = batch.to(DEVICE)
                valid = torch.ones((batch.size(0), 1), device=DEVICE) * 0.9
                fake = torch.zeros((batch.size(0), 1), device=DEVICE)

                # Discriminator
                opt_d.zero_grad()
                loss_real = adv_loss_fn(discriminator(batch), valid)
                fake_audio, _, _ = local_vae(batch)
                loss_fake = adv_loss_fn(discriminator(fake_audio.detach()), fake)
                d_loss = (loss_real + loss_fake) / 2
                d_loss.backward()
                opt_d.step()

                # VAE
                opt_vae.zero_grad()
                recon, mu, log_var = local_vae(batch)
                g_adv = adv_loss_fn(discriminator(recon), valid)
                g_recon = recon_loss_fn(recon, batch)
                kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
                (g_adv * adv_weight + g_recon * recon_weight + kl * kl_weight).backward()
                opt_vae.step()

            TRAIN["epoch"] = epoch + 1
            TRAIN["message"] = f"epoch {epoch + 1}/{epochs} — recon {g_recon.item():.4f}"
            if g_recon.item() < best:
                best = g_recon.item()
                torch.save(local_vae.state_dict(), TRAINED_CHECKPOINT)

        # Load the freshly trained model and rebuild the latent map.
        if not os.path.exists(TRAINED_CHECKPOINT):
            torch.save(local_vae.state_dict(), TRAINED_CHECKPOINT)
        with _lock:
            load_checkpoint(TRAINED_CHECKPOINT)
            _fit_projection()
        TRAIN["message"] = "done — latent map rebuilt on your data"
    except Exception as exc:  # noqa: BLE001
        TRAIN["message"] = f"error: {exc}"
    finally:
        TRAIN["running"] = False


@app.route("/train", methods=["POST"])
def train():
    if TRAIN["running"]:
        return jsonify({"error": "Training already in progress."}), 409
    if STATE["tensors"] is None:
        return jsonify({"error": "Upload a dataset first."}), 400

    body = request.get_json(silent=True) or {}
    epochs = int(body.get("epochs", 300))
    epochs = max(1, min(epochs, 5000))

    TRAIN.update({"running": True, "epoch": 0, "total": epochs, "message": "starting…"})
    tensors = STATE["tensors"].clone()
    threading.Thread(target=_train_worker, args=(tensors, epochs), daemon=True).start()
    return jsonify({"started": True, "epochs": epochs})


@app.route("/train_status")
def train_status():
    payload = dict(TRAIN)
   
    if not TRAIN["running"] and STATE["coords"] is not None and STATE["pca"] is not None:
        mus = STATE["mus"]
        pca = STATE["pca"]
        payload["dataset"] = _dataset_payload(pca.explained_variance_ratio_[:2]) if mus is not None else None
    return jsonify(payload)


if __name__ == "__main__":
    print(f"Device: {DEVICE} | Checkpoint: {STATE['checkpoint']}")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)


import os
import torch
import torchaudio
import torchaudio.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from model import SimpleNet

# =========================
# AYARLAR
# =========================
BASE_PATH = r"C:\Users\doruk\Desktop\SesProjesi\data"

TRAIN_FLAC = os.path.join(BASE_PATH, "ASVspoof2019_LA_train", "flac")
TRAIN_PROTOCOL = os.path.join(
    BASE_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.train.trn.txt"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"📌 Cihaz: {DEVICE}")

# =========================
# FEATURE EXTRACTION (MFCC + Delta + Spectral)
# =========================
mfcc_transform = torchaudio.transforms.MFCC(
    sample_rate=16000,
    n_mfcc=40,
    melkwargs={"n_mels": 64, "n_fft": 512}
)

def extract_features(waveform):
    # Mono'ya çevir
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # MFCC: (1, 40, T)
    mfcc = mfcc_transform(waveform)

    # Delta ve delta-delta
    delta = torchaudio.functional.compute_deltas(mfcc)
    delta2 = torchaudio.functional.compute_deltas(delta)

    # Zaman ekseninde ortalama al
    mfcc_mean   = mfcc.mean(dim=-1).squeeze(0)    # (40,)
    delta_mean  = delta.mean(dim=-1).squeeze(0)   # (40,)
    delta2_mean = delta2.mean(dim=-1).squeeze(0)  # (40,)

    # Spektral özellikler
    spec = torch.abs(torch.stft(
        waveform.squeeze(0),
        n_fft=512,
        return_complex=True
    ))  # (257, T)
    spec_mean = spec.mean(dim=-1)[:36]  # ilk 36 frekans bandı

    # Hepsini birleştir: 40+40+40+36 = 156
    features = torch.cat([mfcc_mean, delta_mean, delta2_mean, spec_mean])
    return features

# =========================
# DATASET HAZIRLAMA (dengeli)
# =========================
def prepare_dataset(flac_dir, protocol_file, limit_per_class=2000):
    bonafide_X, spoof_X = [], []

    with open(protocol_file, "r") as f:
        lines = f.readlines()

    for line in lines:
        if len(bonafide_X) >= limit_per_class and len(spoof_X) >= limit_per_class:
            break

        parts = line.strip().split()
        file_id = parts[1]
        label = parts[-1]
        file_path = os.path.join(flac_dir, file_id + ".flac")

        if not os.path.exists(file_path):
            continue

        is_bonafide = (label == "bonafide")
        if is_bonafide and len(bonafide_X) >= limit_per_class:
            continue
        if not is_bonafide and len(spoof_X) >= limit_per_class:
            continue

        try:
            waveform, sr = torchaudio.load(file_path)
            if sr != 16000:
                waveform = F.resample(waveform, sr, 16000)
            features = extract_features(waveform)
        except Exception:
            continue

        if is_bonafide:
            bonafide_X.append(features)
        else:
            spoof_X.append(features)

        toplam = len(bonafide_X) + len(spoof_X)
        if toplam % 200 == 0:
            print(f"  Bonafide: {len(bonafide_X)} | Spoof: {len(spoof_X)}")

    print(f"✅ Bonafide: {len(bonafide_X)} | Spoof: {len(spoof_X)}")
    X = bonafide_X + spoof_X
    y = [0] * len(bonafide_X) + [1] * len(spoof_X)

    if len(X) == 0:
        raise RuntimeError("❌ Dataset boş!")

    return torch.stack(X), torch.tensor(y)

# =========================
# TRAIN
# =========================
def train():
    print("📂 Veri yükleniyor (dengeli, MFCC)...")
    X_train, y_train = prepare_dataset(TRAIN_FLAC, TRAIN_PROTOCOL, limit_per_class=2000)

    # Normalize et
    mean = X_train.mean(dim=0)
    std  = X_train.std(dim=0) + 1e-8
    X_train = (X_train - mean) / std

    # Normalizasyon parametrelerini kaydet (tespit.py kullanacak)
    torch.save({"mean": mean, "std": std}, "norm_params.pth")

    dataset = TensorDataset(X_train, y_train)
    loader  = DataLoader(dataset, batch_size=64, shuffle=True)

    model     = SimpleNet(input_size=156).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_loss = float("inf")

    for epoch in range(25):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

        scheduler.step()
        avg_loss = total_loss / len(loader)
        acc = 100 * correct / total
        print(f"Epoch {epoch+1:02d} | Loss: {avg_loss:.4f} | Doğruluk: {acc:.1f}%")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "model_agirliklari.pth")

    print("✅ Eğitim bitti. En iyi model kaydedildi.")

if __name__ == "__main__":
    train()
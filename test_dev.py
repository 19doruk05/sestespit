import os
import torch
import torchaudio
import torchaudio.functional as F
from model import SimpleNet

BASE_PATH = r"C:\Users\doruk\Desktop\SesProjesi\data"
DEV_FLAC  = os.path.join(BASE_PATH, "ASVspoof2019_LA_dev", "flac")
DEV_PROTOCOL = os.path.join(
    BASE_PATH,
    "ASVspoof2019_LA_cm_protocols",
    "ASVspoof2019.LA.cm.dev.trl.txt"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model yükle
model = SimpleNet(input_size=156).to(DEVICE)
model.load_state_dict(torch.load("model_agirliklari.pth", map_location=DEVICE))
model.eval()

norm = torch.load("norm_params.pth", map_location=DEVICE)
MEAN = norm["mean"].to(DEVICE)
STD  = norm["std"].to(DEVICE)

mfcc_transform = torchaudio.transforms.MFCC(
    sample_rate=16000,
    n_mfcc=40,
    melkwargs={"n_mels": 64, "n_fft": 512}
)

def extract_features(waveform):
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    mfcc   = mfcc_transform(waveform)
    delta  = torchaudio.functional.compute_deltas(mfcc)
    delta2 = torchaudio.functional.compute_deltas(delta)
    mfcc_mean   = mfcc.mean(dim=-1).squeeze(0)
    delta_mean  = delta.mean(dim=-1).squeeze(0)
    delta2_mean = delta2.mean(dim=-1).squeeze(0)
    spec = torch.abs(torch.stft(waveform.squeeze(0), n_fft=512, return_complex=True))
    spec_mean = spec.mean(dim=-1)[:36]
    return torch.cat([mfcc_mean, delta_mean, delta2_mean, spec_mean])

# Test et
with open(DEV_PROTOCOL, "r") as f:
    lines = f.readlines()

dogru = 0
yanlis = 0
limit = 200  # ilk 200 dosyayı test et

for line in lines[:limit]:
    parts = line.strip().split()
    file_id = parts[1]
    label   = parts[-1]
    file_path = os.path.join(DEV_FLAC, file_id + ".flac")

    if not os.path.exists(file_path):
        continue

    try:
        waveform, sr = torchaudio.load(file_path)
        if sr != 16000:
            waveform = F.resample(waveform, sr, 16000)
        features = extract_features(waveform).to(DEVICE)
        features = (features - MEAN) / STD
        features = features.unsqueeze(0)

        with torch.no_grad():
            output = model(features)
            pred   = torch.argmax(output, dim=1).item()

        gercek = 0 if label == "bonafide" else 1
        if pred == gercek:
            dogru += 1
        else:
            yanlis += 1
    except Exception:
        continue

toplam = dogru + yanlis
print(f"Test sonucu: {dogru}/{toplam} doğru")
print(f"Doğruluk: %{100*dogru/toplam:.1f}")

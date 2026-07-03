import torch
import torchaudio
import torchaudio.functional as F
from model import SimpleNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model yükle
model = SimpleNet(input_size=156).to(DEVICE)
model.load_state_dict(torch.load("model_agirliklari.pth", map_location=DEVICE))
model.eval()

# Normalizasyon parametrelerini yükle
norm = torch.load("norm_params.pth", map_location=DEVICE)
MEAN = norm["mean"].to(DEVICE)
STD  = norm["std"].to(DEVICE)

# MFCC dönüşümü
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

    spec = torch.abs(torch.stft(
        waveform.squeeze(0),
        n_fft=512,
        return_complex=True
    ))
    spec_mean = spec.mean(dim=-1)[:36]

    return torch.cat([mfcc_mean, delta_mean, delta2_mean, spec_mean])

def tespit_et(dosya_yolu):
    waveform, sr = torchaudio.load(dosya_yolu)
    if sr != 16000:
        waveform = F.resample(waveform, sr, 16000)

    features = extract_features(waveform).to(DEVICE)
    features = (features - MEAN) / STD          # normalize et
    features = features.unsqueeze(0)            # (1, 156)

    with torch.no_grad():
        output = model(features)
        probs  = torch.softmax(output, dim=1)
        pred   = torch.argmax(output, dim=1).item()
        guven  = probs[0][pred].item() * 100

    if pred == 1:
        return f"SAHTE (Spoof) — %{guven:.0f} güven"
    else:
        return f"GERÇEK (Bonafide) — %{guven:.0f} güven"
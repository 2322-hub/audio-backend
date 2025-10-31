from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchaudio
import soundfile as sf
import numpy as np
import torch.nn.functional as F
import os

# Initialize FastAPI app
app = FastAPI()

# Allow requests from your frontend (adjust origins as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load TorchScript model
base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, "resnet18audio.pt")

try:
    model = torch.jit.load(model_path, map_location="cpu")
    model.eval()
    print("✅ TorchScript model loaded successfully")
except Exception as e:
    print("⚠️ Could not load model:", repr(e))
    model = None

# Class labels (adjust to match your training)
labels = ["collision", "crash", "engine", "honking", "music", "silence", "speech", "tire skidding"]

@app.get("/ping")
def ping():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # 1. Read audio
        data, sr = sf.read(file.file, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)  # convert stereo to mono
        waveform = torch.tensor(data).unsqueeze(0)

        # 2. Resample to 16kHz
        target_sr = 16000
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)

        # 3. Mel-spectrogram
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sr, n_fft=400, hop_length=160, n_mels=80
        )(waveform)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)

        # 4. Pad/truncate to 800 frames
        max_len = 800
        if mel.size(2) < max_len:
            mel = F.pad(mel, (0, max_len - mel.size(2)))
        else:
            mel = mel[:, :, :max_len]

        # 5. ResNet expects 3 channels
        mel = mel.unsqueeze(0)  # [1,1,80,800]
        mel = mel.repeat(1, 3, 1, 1)

        # 6. Inference
        with torch.no_grad():
            outputs = model(mel)
            pred = torch.argmax(outputs, dim=1).item()

        return {"prediction": labels[pred]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print(">>> Starting FastAPI server...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
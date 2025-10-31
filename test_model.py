import torch, os

model_path = os.path.join(os.path.dirname(__file__), "resnet18audio.pt")

try:
    model = torch.jit.load(model_path, map_location="cpu")
    model.eval()
    print("✅ Model loaded successfully")
except Exception as e:
    print("⚠️ Could not load model:", repr(e))
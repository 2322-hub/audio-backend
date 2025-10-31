import torch
import os

model_path = os.path.join(os.path.dirname(__file__), "resnet18audio.pt")

try:
    obj = torch.load(model_path, map_location="cpu")
    print("Loaded object type:", type(obj))
    if isinstance(obj, dict):
        print("Keys:", list(obj.keys())[:10])
except Exception as e:
    print("Error loading model:", repr(e))
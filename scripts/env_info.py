"""Affiche les versions de l'environnement (à copier dans la partie 4 : reproductibilité)."""
import importlib
import platform
import sys

print("Python        :", sys.version.split()[0], f"({platform.platform()})")
for mod in ["torch", "torchvision", "segmentation_models_pytorch", "albumentations",
            "cv2", "numpy", "onnx", "onnxruntime", "gradio"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod:<14}:", getattr(m, "__version__", "?"))
    except ImportError:
        print(f"{mod:<14}: non installé")

try:
    import torch
    print("CUDA dispo    :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA (torch)  :", torch.version.cuda)
        print("GPU           :", torch.cuda.get_device_name(0))
except ImportError:
    pass

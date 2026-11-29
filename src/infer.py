"""Inférence partagée (démo, export, vidéo) : chargement PyTorch ou ONNX, pré/post-traitement, superposition."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), np.float32)


def preprocess(rgb: np.ndarray, size: int) -> np.ndarray:
    """RGB uint8 (H,W,3) -> float32 (1,3,size,size) normalisé ImageNet (identique à l'entraînement)."""
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def postprocess(logits: np.ndarray, orig_hw, thr: float = 0.5):
    """logits (1,1,s,s) -> (proba (H,W), masque bool (H,W)) à la taille d'origine."""
    p = 1.0 / (1.0 + np.exp(-logits[0, 0].astype(np.float32)))
    h, w = orig_hw
    p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    return p, p > thr


def overlay(rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 120), alpha: float = 0.40) -> np.ndarray:
    """Remplissage translucide + contour net du masque prédit."""
    out = rgb.copy()
    m = mask.astype(bool)
    if m.any():
        col = np.array(color, np.float32)
        out[m] = ((1 - alpha) * out[m].astype(np.float32) + alpha * col).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, max(1, round(min(rgb.shape[:2]) / 250)))
    return out


def build_torch_model(arch: str, encoder: str):
    import segmentation_models_pytorch as smp
    cls = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus,
           "segformer": smp.Segformer, "manet": smp.MAnet}[arch]
    return cls(encoder, encoder_weights=None, in_channels=3, classes=1)


def load_torch_model(run_dir, device="cpu"):
    import torch
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device)
    a = ck["args"]
    model = build_torch_model(a["arch"], a["encoder"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), a["img_size"], f"{a['arch']}-{a['encoder']}"


class Predictor:
    """backend = 'pytorch' ou 'onnx'. predict() renvoie proba, masque et latences (ms)."""

    def __init__(self, run_dir, backend="pytorch", onnx_path=None, device=None):
        self.run_dir = Path(run_dir)
        self.backend = backend
        self.name = self.run_dir.name
        if backend == "pytorch":
            import torch
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.model, self.size, self.arch = load_torch_model(run_dir, self.device)
            self.provider = str(self.device)
        elif backend == "onnx":
            import onnxruntime as ort
            onnx_path = Path(onnx_path or Path("onnx") / f"{self.name}.onnx")
            if not onnx_path.exists():
                raise FileNotFoundError(f"{onnx_path} introuvable : lancer scripts/export_onnx.py")
            self.size = json.loads((self.run_dir / "config.json").read_text())["img_size"]
            self.arch = "onnx"
            avail = ort.get_available_providers()
            prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
            self.sess = ort.InferenceSession(str(onnx_path), providers=prov)
            self.provider = self.sess.get_providers()[0]
        else:
            raise ValueError(backend)

    def logits(self, x: np.ndarray) -> np.ndarray:
        if self.backend == "pytorch":
            import torch
            with torch.no_grad():
                t = torch.from_numpy(x).to(self.device)
                out = self.model(t)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                return out.float().cpu().numpy()
        return self.sess.run(["logits"], {"input": x})[0]

    def predict(self, rgb: np.ndarray, thr: float = 0.5):
        t0 = time.perf_counter()
        x = preprocess(rgb, self.size)
        lg = self.logits(x)
        prob, mask = postprocess(lg, rgb.shape[:2], thr)
        ms = (time.perf_counter() - t0) * 1000
        return {"prob": prob, "mask": mask, "ms": ms}

"""Entraînement U-Net (encodeur pré-entraîné) pour la segmentation de polypes.

Exemple (Colab) :
    python scripts/train.py --epochs 50 --bs 16 --out runs/unet_r34

Sorties dans --out : best.pt, last.pt, history.csv, curves.png, predictions.png,
test_metrics.json, config.json
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, PolypDataset  # noqa: E402
from src.losses import DiceBCELoss  # noqa: E402
from src.metrics import MetricAccumulator  # noqa: E402


import os, shutil, tempfile


def safe_save(obj, path, retries=3):
    """Sauvegarde locale fiable, puis copie vers la destination (Drive) avec réessais.
    Une erreur de Drive ne fait plus planter l'entraînement."""
    path = Path(path)
    tmp = Path(tempfile.gettempdir()) / f"_ckpt_{path.parent.name}_{path.name}"
    torch.save(obj, tmp)
    for k in range(retries):
        try:
            shutil.copyfile(tmp, path)
            return True
        except Exception as e:
            print(f"[!] copie de {path.name} échouée ({type(e).__name__}), essai {k + 1}/{retries}")
            time.sleep(3)
    print(f"[!] {path.name} NON sauvegardé ; l'entraînement continue")
    return False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(arch, encoder, weights):
    cls = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus,
           "segformer": smp.Segformer, "manet": smp.MAnet}[arch]
    try:
        return cls(encoder, encoder_weights=weights, in_channels=3, classes=1)
    except Exception as e:  # pas de réseau pour les poids pré-entraînés
        print(f"[!] Poids '{weights}' indisponibles ({type(e).__name__}) -> encodeur aléatoire")
        return cls(encoder, encoder_weights=None, in_channels=3, classes=1)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, desc=""):
    train = optimizer is not None
    model.train(train)
    acc, loss_sum, n = MetricAccumulator(), 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(x)
            loss, _, _ = criterion(logits.float(), y)   # perte en float32 (stabilité)
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * x.shape[0]
        n += x.shape[0]
        acc.update(logits.detach().float(), y)
    out = acc.compute()
    out["loss"] = loss_sum / max(n, 1)
    return out


@torch.no_grad()
def measure_speed(model, device, size, n=50):
    """Latence d'inférence (batch=1) et FPS, après échauffement."""
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    return {"ms_per_image": ms, "fps": 1000 / ms}


@torch.no_grad()
def save_predictions(model, ds, device, path, k=6):
    model.eval()
    idx = np.linspace(0, len(ds) - 1, k).astype(int)
    fig, ax = plt.subplots(3, k, figsize=(2.6 * k, 8))
    for j, i in enumerate(idx):
        x, y = ds[i]
        pred = (torch.sigmoid(model(x[None].to(device)))[0, 0] > 0.5).cpu().numpy()
        img = (x.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
        for r, (im, cm, title) in enumerate([(img, None, "Image"), (y[0], "gray", "Masque réel"),
                                             (pred, "gray", "Prédiction")]):
            ax[r, j].imshow(im, cmap=cm)
            ax[r, j].axis("off")
            if j == 0:
                ax[r, j].set_title(title, fontsize=10, loc="left")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def save_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Perte (Dice + BCE)"); ax[0].set_xlabel("époque"); ax[0].legend()
    ax[1].plot(ep, [h["train_dice"] for h in history], label="train")
    ax[1].plot(ep, [h["val_dice"] for h in history], label="val")
    ax[1].set_title("Dice"); ax[1].set_xlabel("époque"); ax[1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="unet", choices=["unet", "unetplusplus", "deeplabv3plus", "segformer", "manet"])
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--weights", default="imagenet", help="imagenet ou none")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--img_size", type=int, default=352)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=15, help="arrêt anticipé (0 = désactivé)")
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "kvasir-seg"))
    ap.add_argument("--splits_dir", default=str(ROOT / "splits"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "unet_r34"))
    ap.add_argument("--resume", action="store_true", help="reprendre depuis out/last.pt")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"Device : {device} | sortie : {out}")

    mk = lambda s: PolypDataset(s, args.data_dir, args.splits_dir, size=args.img_size)
    ds = {s: mk(s) for s in ("train", "val", "test")}
    pin = device.type == "cuda"
    loaders = {
        "train": DataLoader(ds["train"], args.bs, shuffle=True, num_workers=args.workers,
                            pin_memory=pin, drop_last=True),
        "val": DataLoader(ds["val"], args.bs, num_workers=args.workers, pin_memory=pin),
        "test": DataLoader(ds["test"], args.bs, num_workers=args.workers, pin_memory=pin),
    }
    print({s: len(d) for s, d in ds.items()})

    model = build_model(args.arch, args.encoder, None if args.weights == "none" else args.weights).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history, best_dice, start, bad = [], -1.0, 1, 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, best_dice, start, bad = ck["history"], ck["best_dice"], ck["epoch"] + 1, ck["bad"]
        print(f"Reprise à l'époque {start} (meilleur Dice val = {best_dice:.4f})")

    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler, f"train {epoch}")
        va = run_epoch(model, loaders["val"], criterion, device, desc=f"val   {epoch}")
        scheduler.step()
        history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                        "train_loss": tr["loss"], "train_dice": tr["dice"],
                        "val_loss": va["loss"], "val_dice": va["dice"], "val_iou": va["iou"],
                        "val_sensitivity": va["sensitivity"]})
        improved = va["dice"] > best_dice
        if improved:
            best_dice, bad = va["dice"], 0
            safe_save({"model": model.state_dict(), "args": vars(args), "epoch": epoch,
                        "val_dice": best_dice}, out / "best.pt")
        else:
            bad += 1
        safe_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history, "best_dice": best_dice,
                    "epoch": epoch, "bad": bad}, out / "last.pt")
        print(f"[{epoch:03d}/{args.epochs}] train loss {tr['loss']:.4f} dice {tr['dice']:.4f} | "
              f"val loss {va['loss']:.4f} dice {va['dice']:.4f} iou {va['iou']:.4f} | "
              f"{time.time() - t0:.0f}s {'*' if improved else ''}")
        if args.patience and bad >= args.patience:
            print(f"Arrêt anticipé : pas d'amélioration depuis {args.patience} époques")
            break

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)
    save_curves(history, out / "curves.png")

    # Évaluation finale sur le test avec le MEILLEUR modèle (choisi sur la validation)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    te = run_epoch(model, loaders["test"], criterion, device, desc="test")
    te.update(measure_speed(model, device, args.img_size))
    te["best_val_dice"] = best_dice
    te["n_params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
    (out / "test_metrics.json").write_text(json.dumps(te, indent=2))
    save_predictions(model, ds["test"], device, out / "predictions.png")
    print("\n=== TEST (meilleur modèle) ===")
    for k, v in te.items():
        print(f"  {k:<16} {v:.4f}")


if __name__ == "__main__":
    main()

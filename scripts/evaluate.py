"""Évalue un ou plusieurs modèles entraînés sur un jeu de données (Kvasir test, ou dataset externe)."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, PolypDataset  # noqa: E402
from src.metrics import batch_metrics  # noqa: E402
from train import build_model, measure_speed  # noqa: E402


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def evaluate_run(run_dir, ds, device, bs, name, worst_k):
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device)
    a = ck["args"]
    model = build_model(a["arch"], a["encoder"], None).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    size = a["img_size"]

    loader = DataLoader(ds, bs, num_workers=2)
    per = {k: [] for k in ("dice", "iou", "sensitivity", "precision")}
    for x, y in loader:
        m = batch_metrics(model(x.to(device)), y.to(device))
        for k in per:
            per[k].extend(m[k].cpu().tolist())
    dice = np.array(per["dice"])
    res = {k: float(np.mean(v)) for k, v in per.items()}
    res["dice_ci95"] = boot_ci(dice)
    res["dice_median"] = float(np.median(dice))
    res["dice_std"] = float(dice.std())
    res["pct_dice_below_0.5"] = float((dice < 0.5).mean() * 100)   # échecs « graves »
    res["n_images"] = len(ds)
    res.update(measure_speed(model, device, size))
    res["n_params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["model"] = f"{a['arch']}-{a['encoder']}"

    # Analyse d'erreurs : les pires cas
    worst = np.argsort(dice)[:worst_k]
    fig, ax = plt.subplots(3, worst_k, figsize=(2.6 * worst_k, 8), squeeze=False)
    for j, i in enumerate(worst):
        x, y = ds[int(i)]
        pred = (torch.sigmoid(model(x[None].to(device)))[0, 0] > 0.5).cpu().numpy()
        img = (x.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
        ax[0, j].imshow(img); ax[0, j].set_title(f"{ds.names[int(i)][:14]}\nDice={dice[i]:.2f}", fontsize=8)
        ax[1, j].imshow(y[0], cmap="gray"); ax[2, j].imshow(pred, cmap="gray")
        for r in range(3):
            ax[r, j].axis("off")
    ax[1, 0].set_title("Masque réel", fontsize=8, loc="left")
    ax[2, 0].set_title("Prédiction", fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig(Path(run_dir) / f"worst_{name}.png", dpi=120)
    plt.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True, help="dossier contenant images/ et masks/")
    ap.add_argument("--split", default="test", help="train/val/test (fichier splits/) ou 'all' (toutes les images)")
    ap.add_argument("--splits_dir", default=str(ROOT / "splits"))
    ap.add_argument("--name", default="eval")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--worst", type=int, default=6)
    ap.add_argument("--img_size", type=int, default=None, help="par défaut : taille utilisée à l'entraînement")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    splits_dir = args.splits_dir
    split = args.split
    if split == "all":
        names = sorted(p.name for p in (data_dir / "images").iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})
        tmp = Path(tempfile.mkdtemp())
        (tmp / "all.txt").write_text("\n".join(names) + "\n")
        splits_dir = tmp

    results = {}
    for run in args.runs:
        size = args.img_size or json.loads((Path(run) / "config.json").read_text())["img_size"]
        ds = PolypDataset(split, data_dir, splits_dir, size=size)
        print(f"\n>>> {run} sur {args.name} ({len(ds)} images)")
        results[run] = evaluate_run(run, ds, device, args.bs, args.name, args.worst)
        r = results[run]
        print(f"    Dice {r['dice']:.4f} [{r['dice_ci95'][0]:.3f}-{r['dice_ci95'][1]:.3f}] | IoU {r['iou']:.4f} | "
              f"Sens {r['sensitivity']:.4f} | Préc {r['precision']:.4f} | {r['ms_per_image']:.1f} ms ({r['fps']:.0f} FPS)")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(results, indent=2))
    lines = ["| Modèle | Dice (IC 95 %) | IoU | Sensibilité | Précision | Dice < 0,5 | ms/img | FPS | Params (M) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for run, r in results.items():
        lines.append(f"| {Path(run).name} ({r['model']}) | {r['dice']:.3f} ({r['dice_ci95'][0]:.3f}-{r['dice_ci95'][1]:.3f}) | "
                     f"{r['iou']:.3f} | {r['sensitivity']:.3f} | {r['precision']:.3f} | {r['pct_dice_below_0.5']:.1f} % | "
                     f"{r['ms_per_image']:.1f} | {r['fps']:.0f} | {r['n_params_M']:.1f} |")
    (out / f"{args.name}.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()

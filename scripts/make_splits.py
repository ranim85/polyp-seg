"""Split reproductible 80/10/10 : écrit splits/train.txt, val.txt, test.txt (noms de fichiers)."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "kvasir-seg" / "images"
OUT = ROOT / "splits"
SEED = 42


def main():
    if not IMG_DIR.exists():
        sys.exit(f"Introuvable : {IMG_DIR}. Lancer d'abord scripts/download_data.py")
    names = sorted(p.name for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not names:
        sys.exit("Aucune image trouvée.")
    rng = random.Random(SEED)
    rng.shuffle(names)
    n = len(names)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    parts = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }
    OUT.mkdir(exist_ok=True)
    for key, items in parts.items():
        (OUT / f"{key}.txt").write_text("\n".join(items) + "\n")
        print(f"{key}: {len(items)} images")


if __name__ == "__main__":
    main()

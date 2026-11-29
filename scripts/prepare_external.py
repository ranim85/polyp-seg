"""Prépare un dataset externe (zip) au format du projet : <out_root>/<name>/images/*.png et masks/*.png."""
import argparse
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_RE = re.compile(r"(mask|ground|truth|(^|[^a-z])gt([^a-z]|$)|label|annot)", re.I)


def list_images(d: Path):
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("._"))


def key_of(stem: str):
    """Clé d'appariement : dernier groupe de chiffres (12, p12, 12_mask -> 12), sinon nom nettoyé."""
    nums = re.findall(r"\d+", stem)
    if nums:
        return str(int(nums[-1]))
    return re.sub(r"(mask|gt|groundtruth|_)", "", stem.lower())


def find_dirs(root: Path):
    groups = defaultdict(list)
    for d in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        if "__MACOSX" in d.parts:
            continue
        n = len(list_images(d))
        if n >= 20:
            groups["mask" if MASK_RE.search(str(d.relative_to(root))) else "image"].append((d, n))
    return groups


def show_tree(root: Path, depth=3):
    for d in sorted([root] + [p for p in root.rglob("*") if p.is_dir()]):
        if "__MACOSX" in d.parts or len(d.relative_to(root).parts) > depth:
            continue
        exts = defaultdict(int)
        for p in d.iterdir():
            if p.is_file():
                exts[p.suffix.lower()] += 1
        print(f"  {d.relative_to(root) if d != root else '.'}/  {dict(exts)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out_root", default="/content")
    ap.add_argument("--name", default=None)
    ap.add_argument("--images_dir", default=None)
    ap.add_argument("--masks_dir", default=None)
    args = ap.parse_args()

    zpath = Path(args.zip)
    name = args.name or re.sub(r"[^a-z0-9]+", "-", zpath.stem.lower()).strip("-")
    raw = Path(args.out_root) / "_raw" / name
    dst = Path(args.out_root) / name
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    print(f"Extraction de {zpath.name} ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)

    if args.images_dir and args.masks_dir:
        img_dir, msk_dir = raw / args.images_dir, raw / args.masks_dir
    else:
        g = find_dirs(raw)
        if len(g["image"]) != 1 or len(g["mask"]) != 1:
            print("\n[!] Détection ambiguë. Arborescence trouvée :")
            show_tree(raw)
            print(f"\nImages candidates : {[str(d.relative_to(raw)) for d, _ in g['image']]}")
            print(f"Masques candidats : {[str(d.relative_to(raw)) for d, _ in g['mask']]}")
            print("Relancer avec --images_dir <dossier> --masks_dir <dossier> (relatifs à l'extraction).")
            sys.exit(2)
        img_dir, msk_dir = g["image"][0][0], g["mask"][0][0]
    print(f"Images : {img_dir.relative_to(raw)} | Masques : {msk_dir.relative_to(raw)}")

    imgs, msks = list_images(img_dir), list_images(msk_dir)
    by_stem_m = {p.stem: p for p in msks}
    by_key_m = defaultdict(list)
    for p in msks:
        by_key_m[key_of(p.stem)].append(p)

    pairs, unmatched = [], []
    for p in imgs:
        m = by_stem_m.get(p.stem)
        if m is None:
            c = by_key_m.get(key_of(p.stem), [])
            m = c[0] if len(c) == 1 else None
        (pairs if m is not None else unmatched).append((p, m) if m is not None else p)
    print(f"{len(imgs)} images | {len(msks)} masques | {len(pairs)} paires")
    if unmatched:
        print(f"[!] {len(unmatched)} images sans masque (ex. {[u.name for u in unmatched[:3]]})")
    if len(pairs) < 0.9 * len(imgs):
        print("[!] Trop peu de paires : vérifier le nommage (exemples ci-dessous) puis me les envoyer.")
        print("   images :", [p.name for p in imgs[:3]], "| masques :", [p.name for p in msks[:3]])
        sys.exit(3)

    if dst.exists():
        shutil.rmtree(dst)
    (dst / "images").mkdir(parents=True)
    (dst / "masks").mkdir()
    empty, sizes = 0, set()
    for i, (ip, mp) in enumerate(pairs):
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            print(f"[!] lecture impossible : {ip.name} / {mp.name}")
            continue
        if mk.shape != im.shape[:2]:
            mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        mk = ((mk > 127) * 255).astype(np.uint8)
        empty += int(mk.max() == 0)
        sizes.add(im.shape[:2])
        stem = f"{i:04d}_{ip.stem}"
        cv2.imwrite(str(dst / "images" / f"{stem}.png"), im)
        cv2.imwrite(str(dst / "masks" / f"{stem}.png"), mk)
    print(f"OK -> {dst}  ({len(list(dst.glob('images/*')))} paires) | tailles : {sorted(sizes)[:3]}")
    print(f"Masques vides (aucun polype) : {empty}")
    shutil.rmtree(raw)


if __name__ == "__main__":
    main()

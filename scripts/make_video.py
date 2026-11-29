"""Génère une vidéo de démonstration (original | segmentation) : vidéo de secours pour la présentation."""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.infer import Predictor, overlay  # noqa: E402


def frames_from_images(d, max_frames):
    files = sorted((p for p in Path(d).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif"}),
                   key=lambda p: int((re.findall(r"\d+", p.stem) or ["0"])[-1]))
    for p in files[:max_frames]:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None:
            yield cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def frames_from_video(path, max_frames, stride):
    cap = cv2.VideoCapture(str(path))
    i = n = 0
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            n += 1
            yield cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def fit(img, W, H):
    """Redimensionne dans un cadre W x H en gardant les proportions (bandes noires) : toutes les images
    d'une vidéo doivent avoir la même taille, sinon l'encodeur les ignore sans erreur."""
    h, w = img.shape[:2]
    sc = min(W / w, H / h)
    nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
    canvas = np.zeros((H, W, 3), np.uint8)
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh))
    return canvas


def put_text(img, text):
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def h264(src, dst):
    """Ré-encode en H.264 (lisible partout, y compris dans le navigateur) si ffmpeg est disponible."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vcodec", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "23", str(dst)])
        if r.returncode == 0:
            return True
    shutil.copyfile(src, dst)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--backend", default="pytorch", choices=["pytorch", "onnx"])
    ap.add_argument("--video", default=None)
    ap.add_argument("--images_dir", default=None)
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--max_frames", type=int, default=300)
    ap.add_argument("--stride", type=int, default=1, help="pour --video : garder 1 image sur N")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=480, help="largeur de chaque panneau")
    ap.add_argument("--onnx_dir", default="onnx")
    args = ap.parse_args()
    if not (args.video or args.images_dir):
        sys.exit("Donner --video ou --images_dir")

    pred = Predictor(args.run, args.backend, onnx_path=Path(args.onnx_dir) / f"{Path(args.run).name}.onnx")
    frames = (frames_from_video(args.video, args.max_frames, args.stride) if args.video
              else frames_from_images(args.images_dir, args.max_frames))
    tmp = Path(args.out).with_suffix(".tmp.mp4")
    writer, n, lat, cell = None, 0, [], None
    label = f"{pred.name} ({pred.backend}, {pred.provider})"
    for rgb in frames:
        r = pred.predict(rgb, args.thr)
        lat.append(r["ms"])
        h, w = rgb.shape[:2]
        if cell is None:                                   # cadre fixé par la 1re image
            cell = (args.width, max(2, int(h * args.width / w) // 2 * 2))
        left = fit(rgb, *cell)
        right = fit(overlay(rgb, r["mask"]), *cell)
        put_text(left, "Image originale")
        put_text(right, f"{label} | {r['ms']:.0f} ms ({1000 / r['ms']:.0f} FPS)")
        panel = np.concatenate([left, right], axis=1)
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                     (panel.shape[1], panel.shape[0]))
        writer.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        n += 1
    if writer is None:
        sys.exit("Aucune image lue.")
    writer.release()
    ok = h264(tmp, args.out)
    tmp.unlink(missing_ok=True)
    lat = np.array(lat[1:] if len(lat) > 1 else lat)       # on ignore la 1re image (échauffement)
    print(f"{n} images -> {args.out} ({'H.264' if ok else 'mp4v, ffmpeg absent'})")
    print(f"Latence moyenne bout en bout : {lat.mean():.1f} ms  ({1000 / lat.mean():.0f} FPS)")


if __name__ == "__main__":
    main()

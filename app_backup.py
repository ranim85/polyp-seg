"""Démo Gradio : segmentation de polypes sur image ou vidéo, choix du modèle et du moteur (PyTorch / ONNX)."""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_video import h264  # noqa: E402
from src.infer import Predictor, overlay  # noqa: E402

RUNS_DIR = ROOT / "runs"
ONNX_DIR = ROOT / "onnx"
DISCLAIMER = ("Prototype de recherche (projet de cours). Ne constitue pas un dispositif médical et ne doit "
              "pas servir à un diagnostic.")
_cache = {}


def list_runs():
    return sorted(p.parent.name for p in RUNS_DIR.glob("*/best.pt"))


def get_predictor(run, backend):
    key = (run, backend)
    if key not in _cache:
        try:
            p = Predictor(RUNS_DIR / run, backend, onnx_path=ONNX_DIR / f"{run}.onnx")
        except FileNotFoundError as e:
            raise gr.Error(str(e))
        p.predict(np.zeros((p.size, p.size, 3), np.uint8))        # échauffement (1re inférence plus lente)
        _cache[key] = p
    return _cache[key]


def load_rgb(path):
    """Lit une image (JPG, PNG, BMP, TIFF, WebP ; JPEG XL si le plugin est installé) en RGB uint8."""
    path = str(path)
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is not None:
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    try:
        from PIL import Image, ImageOps
        try:
            import pillow_jxl  # noqa: F401  (JPEG XL, optionnel)
        except ImportError:
            pass
        with Image.open(path) as pil:
            return np.array(ImageOps.exif_transpose(pil).convert("RGB"))
    except Exception:
        ext = Path(path).suffix.lower()
        hint = " Le format JPEG XL (.jxl) n'est pas pris en charge." if ext == ".jxl" else ""
        raise gr.Error(f"Impossible de lire cette image ({ext or 'format inconnu'}).{hint} "
                       "Convertis-la en JPG ou PNG (Enregistrer sous, ou capture d'écran) puis réessaie.")


def segment_image(img_path, run, backend, thr, alpha):
    if img_path is None:
        raise gr.Error("Ajoute d'abord une image.")
    img = load_rgb(img_path)
    p = get_predictor(run, backend)
    r = p.predict(img, thr)
    area = r["mask"].mean() * 100
    verdict = f"Zone détectée : **{area:.1f} %** de l'image" if r["mask"].any() else "**Aucun polype détecté**"
    info = (f"{verdict}  \nModèle : `{run}` ({p.backend}, {p.provider})  \n"
            f"Latence bout en bout : **{r['ms']:.0f} ms** ({1000 / r['ms']:.0f} FPS), "
            f"image {img.shape[1]}×{img.shape[0]} redimensionnée à {p.size}×{p.size}")
    return overlay(img, r["mask"], alpha=alpha), (r["mask"] * 255).astype(np.uint8), info


def segment_video(path, run, backend, thr, max_frames, stride, progress=gr.Progress()):
    if not path:
        raise gr.Error("Ajoute d'abord une vidéo.")
    p = get_predictor(run, backend)
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    writer, n, i, lat = None, 0, 0, []
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % int(stride) == 0:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            r = p.predict(rgb, thr)
            lat.append(r["ms"])
            out = overlay(rgb, r["mask"])
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), src_fps / int(stride),
                                         (out.shape[1], out.shape[0]))
            writer.write(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            n += 1
            if n % 10 == 0:
                progress(n / max_frames, desc=f"{n} images traitées")
        i += 1
    cap.release()
    if writer is None:
        raise gr.Error("Impossible de lire cette vidéo.")
    writer.release()
    final = tmp.with_name("segmentation.mp4")
    h264(tmp, final)
    lat = np.array(lat[1:] if len(lat) > 1 else lat)
    info = (f"{n} images traitées avec `{run}` ({p.backend}, {p.provider})  \n"
            f"Latence moyenne bout en bout : **{lat.mean():.0f} ms** ({1000 / lat.mean():.0f} FPS)")
    return str(final), info


def build_demo(default_run=None, examples_dir=None):
    runs = list_runs()
    if not runs:
        sys.exit(f"Aucun modèle trouvé dans {RUNS_DIR}/*/best.pt")
    default = default_run if default_run in runs else runs[0]
    with gr.Blocks(title="Segmentation de polypes") as demo:
        gr.Markdown("# Segmentation de polypes en coloscopie\n" + DISCLAIMER)
        with gr.Row():
            run = gr.Dropdown(runs, value=default, label="Modèle")
            backend = gr.Radio(["pytorch", "onnx"], value="pytorch", label="Moteur d'inférence")
            thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Seuil de décision")
        with gr.Tabs():
            with gr.Tab("Image"):
                with gr.Row():
                    img_in = gr.Image(label="Image de coloscopie", type="filepath")
                    img_out = gr.Image(label="Segmentation superposée")
                    mask_out = gr.Image(label="Masque prédit")
                alpha = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Opacité de la superposition")
                info = gr.Markdown()
                btn = gr.Button("Segmenter", variant="primary")
                btn.click(segment_image, [img_in, run, backend, thr, alpha], [img_out, mask_out, info])
                if examples_dir and Path(examples_dir).exists():
                    files = sorted(str(p) for p in Path(examples_dir).iterdir()
                                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:6]
                    if files:
                        gr.Examples([[f] for f in files], inputs=img_in, label="Exemples")
            with gr.Tab("Vidéo"):
                with gr.Row():
                    vid_in = gr.Video(label="Vidéo de coloscopie")
                    vid_out = gr.Video(label="Résultat")
                with gr.Row():
                    maxf = gr.Slider(30, 600, value=200, step=10, label="Images maximum")
                    stride = gr.Slider(1, 5, value=1, step=1, label="Garder 1 image sur N")
                vinfo = gr.Markdown()
                vbtn = gr.Button("Segmenter la vidéo", variant="primary")
                vbtn.click(segment_video, [vid_in, run, backend, thr, maxf, stride], [vid_out, vinfo])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="lien public temporaire (utile dans Colab)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--default_run", default="segformer_b2")
    ap.add_argument("--examples_dir", default=None)
    ap.add_argument("--onnx_dir", default=str(ROOT / "onnx"))
    a = ap.parse_args()
    ONNX_DIR = Path(a.onnx_dir)
    build_demo(a.default_run, a.examples_dir).launch(share=a.share, server_port=a.port)

"""Application Gradio : segmentation de polypes et comparaison multi-modèles (PyTorch / ONNX)."""

import argparse
import sys
import tempfile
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
DISCLAIMER = (
    "Prototype de recherche. Ne constitue pas un dispositif médical "
    "et ne doit pas servir à un diagnostic."
)

# Cache : chaque modèle est chargé une seule fois par moteur.
_cache = {}


def log(msg):
    """print + flush : sinon rien n'apparaît dans le journal Colab."""
    print(msg, flush=True)


def list_runs():
    return sorted(p.parent.name for p in RUNS_DIR.glob("*/best.pt"))


def effective_backend(run, backend):
    """Repasse sur PyTorch si le fichier ONNX de ce modèle n'existe pas."""
    if backend == "onnx" and not (ONNX_DIR / f"{run}.onnx").exists():
        return "pytorch"
    return backend


def get_predictor(run, backend):
    backend = effective_backend(run, backend)
    key = (run, backend)

    if key not in _cache:
        try:
            log(f"Chargement du modèle : {run} ({backend})")
            p = Predictor(RUNS_DIR / run, backend, onnx_path=ONNX_DIR / f"{run}.onnx")
            # Échauffement : la 1re inférence est toujours plus lente.
            p.predict(np.zeros((p.size, p.size, 3), np.uint8))
            _cache[key] = p
            log(f"Modèle chargé : {run} | {p.arch} | {p.provider}")
        except Exception as e:
            raise gr.Error(f"Erreur chargement {run} : {e}")

    return _cache[key]


def load_rgb(path):
    """Lit une image (JPG, PNG, BMP, TIFF, WebP...) en RGB uint8."""
    path = str(path)
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is not None:
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as pil:
            return np.array(ImageOps.exif_transpose(pil).convert("RGB"))
    except Exception:
        ext = Path(path).suffix.lower()
        raise gr.Error(f"Impossible de lire cette image ({ext or 'format inconnu'}). "
                       "Convertis-la en JPG ou PNG puis réessaie.")


def load_ground_truth(path, shape):
    """Charge un masque binaire et l'aligne sur l'image originale (shape = (h, w))."""
    gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise gr.Error("Impossible de lire le masque Ground Truth.")
    if gt.shape != shape:
        gt = cv2.resize(gt, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return gt > 127


def calculate_metrics(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    s = pred.sum() + gt.sum()
    if s == 0:                       # pas de polype et rien prédit : parfait
        return 1.0, 1.0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 2.0 * inter / s, inter / union


def segment_image(img_path, run, backend, thr, alpha):
    if img_path is None:
        raise gr.Error("Ajoute une image.")

    img = load_rgb(img_path)
    p = get_predictor(run, backend)
    r = p.predict(img, thr)

    area = r["mask"].mean() * 100
    note = ("  \n*Fichier ONNX absent pour ce modèle : PyTorch utilisé.*"
            if backend != p.backend else "")
    info = (
        f"### Résultat : {run}\n"
        f"- Architecture : {p.arch}\n"
        f"- Moteur : {p.backend}\n"
        f"- Device : {p.provider}\n"
        f"- Zone détectée : {area:.2f} %\n"
        f"- Temps d'inférence : {r['ms']:.2f} ms\n"
        f"{note}"
    )
    return overlay(img, r["mask"], alpha=alpha), (r["mask"].astype(np.uint8) * 255), info


def compare_models(img_path, gt_path, backend, thr, alpha, progress=gr.Progress()):
    if img_path is None:
        raise gr.Error("Ajoute une image de coloscopie.")

    runs = list_runs()
    if not runs:
        raise gr.Error("Aucun modèle best.pt trouvé.")

    img = load_rgb(img_path)
    gt = load_ground_truth(gt_path, img.shape[:2]) if gt_path is not None else None

    results = {}
    for i, run in enumerate(runs):
        progress((i + 1) / len(runs), desc=f"Segmentation avec {run}...")
        p = get_predictor(run, backend)
        r = p.predict(img, thr)

        dice, iou = calculate_metrics(r["mask"], gt) if gt is not None else (None, None)
        results[run] = {
            "overlay": overlay(img, r["mask"], alpha=alpha),
            "mask": r["mask"].astype(np.uint8) * 255,
            "ms": r["ms"],
            "area": r["mask"].mean() * 100,
            "arch": p.arch,
            "backend": p.backend,
            "dice": dice,
            "iou": iou,
        }

    output_images = []
    for run in runs:
        output_images += [results[run]["overlay"], results[run]["mask"]]

    lines = [
        "## Résultats de comparaison",
        "",
        "| Modèle | Architecture | Moteur | Temps (ms) | Zone (%) | Dice | IoU |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for run in runs:
        r = results[run]
        dice_txt = f"{r['dice']:.4f}" if r["dice"] is not None else "N/D"
        iou_txt = f"{r['iou']:.4f}" if r["iou"] is not None else "N/D"
        lines.append(f"| {run} | {r['arch']} | {r['backend']} | {r['ms']:.2f} | "
                     f"{r['area']:.2f} | {dice_txt} | {iou_txt} |")

    lines += ["", f"Image originale : {img.shape[1]} × {img.shape[0]} pixels. "
                  f"Seuil : {thr:.2f}. Moteur demandé : {backend}."]
    if gt is None:
        lines += ["", "**N/D** : Ground Truth non fournie ; Dice et IoU non calculés."]

    # Toujours le même nombre de sorties que de composants (sinon erreur Gradio).
    gt_img = gt.astype(np.uint8) * 255 if gt is not None else None
    return (*output_images, gt_img, "\n".join(lines))


def segment_video(path, run, backend, thr, max_frames, stride, progress=gr.Progress()):
    if not path:
        raise gr.Error("Ajoute une vidéo.")

    p = get_predictor(run, backend)
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    max_frames, stride = int(max_frames), int(stride)

    writer, n, i, lat = None, 0, 0, []
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            r = p.predict(rgb, thr)
            lat.append(r["ms"])
            out = overlay(rgb, r["mask"])
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"),
                                         src_fps / stride, (out.shape[1], out.shape[0]))
            writer.write(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            n += 1
            if n % 10 == 0:
                progress(min(n / max_frames, 1), desc=f"{n} images traitées")
        i += 1
    cap.release()

    if writer is None:
        raise gr.Error("Impossible de lire cette vidéo.")
    writer.release()

    final = tmp.with_name("segmentation.mp4")
    h264(tmp, final)

    avg = float(np.mean(lat))
    info = (f"Images traitées : {n}  \nModèle : `{run}` ({p.backend}, {p.provider})  \n"
            f"Temps moyen : **{avg:.2f} ms** ({1000 / avg:.1f} FPS)")
    return str(final), info


def build_demo(default_run=None, examples_dir=None):
    runs = list_runs()
    if not runs:
        raise RuntimeError(f"Aucun modèle trouvé dans {RUNS_DIR}/*/best.pt")
    default = default_run if default_run in runs else runs[0]

    with gr.Blocks(title="Polyp Segmentation - Multi Model") as demo:
        gr.Markdown("# Polyp Segmentation — Deep Learning\n"
                    "### Comparaison de SegFormer, U-Net et U-Net++\n\n" + DISCLAIMER)

        with gr.Tabs():
            # ONGLET 1 : SEGMENTATION INDIVIDUELLE
            with gr.Tab("Segmentation individuelle"):
                with gr.Row():
                    img_in = gr.Image(label="Image de coloscopie", type="filepath")
                    img_out = gr.Image(label="Résultat superposé")
                    mask_out = gr.Image(label="Masque prédit")
                with gr.Row():
                    run = gr.Dropdown(runs, value=default, label="Modèle")
                    backend = gr.Radio(["pytorch", "onnx"], value="pytorch", label="Moteur")
                thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Seuil")
                alpha = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Opacité")
                info = gr.Markdown()
                btn = gr.Button("Segmenter", variant="primary")
                btn.click(segment_image, [img_in, run, backend, thr, alpha], [img_out, mask_out, info])

                if examples_dir and Path(examples_dir).exists():
                    files = sorted(str(p) for p in Path(examples_dir).iterdir()
                                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:6]
                    if files:
                        gr.Examples([[f] for f in files], inputs=img_in, label="Images exemples")

            # ONGLET 2 : COMPARAISON DES MODÈLES
            with gr.Tab("Comparaison multi-modèles"):
                gr.Markdown("## Comparaison simultanée\nLa même image est traitée par tous les modèles.")
                with gr.Row():
                    cmp_img = gr.Image(label="Image de coloscopie", type="filepath")
                    cmp_gt = gr.Image(label="Ground Truth (facultative)", type="filepath")
                with gr.Row():
                    cmp_backend = gr.Radio(["pytorch", "onnx"], value="pytorch", label="Moteur d'inférence")
                    cmp_thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Seuil de décision")
                    cmp_alpha = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Opacité")
                cmp_btn = gr.Button(f"Comparer les {len(runs)} modèles", variant="primary")

                gr.Markdown("## Prédictions et superpositions")
                output_components = []
                for model in runs:
                    with gr.Group():
                        gr.Markdown(f"### {model}")
                        with gr.Row():
                            ov = gr.Image(label=f"{model} - Overlay")
                            mk = gr.Image(label=f"{model} - Masque")
                        output_components += [ov, mk]

                gt_output = gr.Image(label="Ground Truth utilisée")
                metrics_output = gr.Markdown()
                output_components += [gt_output, metrics_output]

                cmp_btn.click(compare_models,
                              inputs=[cmp_img, cmp_gt, cmp_backend, cmp_thr, cmp_alpha],
                              outputs=output_components)

            # ONGLET 3 : VIDÉO
            with gr.Tab("Segmentation vidéo"):
                with gr.Row():
                    vid_in = gr.Video(label="Vidéo de coloscopie")
                    vid_out = gr.Video(label="Vidéo segmentée")
                video_run = gr.Dropdown(runs, value=default, label="Modèle")
                video_backend = gr.Radio(["pytorch", "onnx"], value="pytorch", label="Moteur")
                video_thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Seuil")
                with gr.Row():
                    maxf = gr.Slider(30, 600, value=100, step=10, label="Images maximum")
                    stride = gr.Slider(1, 5, value=2, step=1, label="Garder 1 image sur N")
                vinfo = gr.Markdown()
                vbtn = gr.Button("Segmenter la vidéo", variant="primary")
                vbtn.click(segment_video,
                           [vid_in, video_run, video_backend, video_thr, maxf, stride],
                           [vid_out, vinfo])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--default_run", default="segformer_b2")
    parser.add_argument("--examples_dir", default=None)
    parser.add_argument("--onnx_dir", default=str(ROOT / "onnx"))
    args = parser.parse_args()

    ONNX_DIR = Path(args.onnx_dir)
    log(f"Modèles : {list_runs()} | ONNX : {sorted(p.stem for p in ONNX_DIR.glob('*.onnx'))}")

    demo = build_demo(args.default_run, args.examples_dir)
    demo.queue(default_concurrency_limit=1).launch(
        share=args.share,
        server_port=args.port,
        server_name="0.0.0.0",
        show_error=True,
    )

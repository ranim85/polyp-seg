"""Exporte un modèle entraîné en ONNX, vérifie l'équivalence avec PyTorch et mesure la vitesse."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.infer import load_torch_model, postprocess, preprocess  # noqa: E402


def export(model, size, path, opset=17):
    dummy = torch.randn(1, 3, size, size)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)   # exporteur classique, le plus fiable
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kw)                # anciennes versions de PyTorch


def bench(fn, n=50, warm=10, sync=None):
    for _ in range(warm):
        fn()
    if sync:
        sync()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        sync()
    ms = (time.perf_counter() - t0) / n * 1000
    return {"ms": ms, "fps": 1000 / ms}


def sample_inputs(data_dir, split, splits_dir, size, k):
    """k images réelles (RGB uint8) si data_dir fourni, sinon bruit."""
    import cv2
    if not data_dir:
        rng = np.random.default_rng(0)
        return [rng.integers(0, 255, (300, 400, 3), dtype=np.uint8) for _ in range(k)]
    names = [l.strip() for l in (Path(splits_dir) / f"{split}.txt").read_text().splitlines() if l.strip()][:k]
    out = []
    for n in names:
        im = cv2.imread(str(Path(data_dir) / "images" / n), cv2.IMREAD_COLOR)
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out_dir", default=str(ROOT / "onnx"))
    ap.add_argument("--data_dir", default=None, help="dossier images/ pour vérifier sur de vraies images")
    ap.add_argument("--split", default="val")
    ap.add_argument("--splits_dir", default=str(ROOT / "splits"))
    ap.add_argument("--n_check", type=int, default=16)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort

    run = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run.name}.onnx"

    model, size, arch = load_torch_model(run, "cpu")
    print(f"Export de {run.name} ({arch}, {size}x{size}) -> {path}")
    export(model, size, path, args.opset)
    onnx.checker.check_model(onnx.load(str(path)))
    size_mb = path.stat().st_size / 1e6
    print(f"ONNX valide ({size_mb:.1f} Mo)")

    # ---- Équivalence PyTorch / ONNX -------------------------------------------------
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    imgs = sample_inputs(args.data_dir, args.split, args.splits_dir, size, args.n_check)
    max_diff, agree = 0.0, []
    for im in imgs:
        x = preprocess(im, size)
        with torch.no_grad():
            lt = model(torch.from_numpy(x)).numpy()
        lo = sess.run(["logits"], {"input": x})[0]
        max_diff = max(max_diff, float(np.abs(lt - lo).max()))
        _, mt = postprocess(lt, im.shape[:2])
        _, mo = postprocess(lo, im.shape[:2])
        agree.append(float((mt == mo).mean()))
    # un batch > 1 doit aussi fonctionner (axe dynamique)
    xb = np.concatenate([preprocess(im, size) for im in imgs[:3]])
    batch_ok = sess.run(["logits"], {"input": xb})[0].shape[0] == len(imgs[:3])
    print(f"Écart max des logits PyTorch vs ONNX : {max_diff:.2e}")
    print(f"Pixels de masque identiques          : {np.mean(agree) * 100:.4f} %  (sur {len(imgs)} images)")
    print(f"Batch dynamique                       : {'OK' if batch_ok else 'ÉCHEC'}")

    # ---- Vitesse (batch = 1, modèle seul) ---------------------------------------------
    x1 = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    t1 = torch.from_numpy(x1)
    res = {}
    with torch.no_grad():
        res["pytorch_cpu"] = bench(lambda: model(t1))
        if torch.cuda.is_available():
            mg, tg = model.cuda(), t1.cuda()
            res["pytorch_gpu"] = bench(lambda: mg(tg), sync=torch.cuda.synchronize)
    res["onnx_cpu"] = bench(lambda: sess.run(["logits"], {"input": x1}))
    if "CUDAExecutionProvider" in ort.get_available_providers():
        sg = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        res["onnx_gpu"] = bench(lambda: sg.run(["logits"], {"input": x1}))

    print(f"\nVitesse (batch=1, modèle seul, {size}x{size}) :")
    for k, v in res.items():
        print(f"  {k:<12} {v['ms']:7.1f} ms   {v['fps']:6.1f} FPS")

    report = {"run": run.name, "arch": arch, "img_size": size, "onnx_mb": size_mb, "opset": args.opset,
              "max_abs_logit_diff": max_diff, "mask_agreement_pct": float(np.mean(agree) * 100),
              "dynamic_batch_ok": bool(batch_ok), "speed": res}
    (out_dir / f"{run.name}_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

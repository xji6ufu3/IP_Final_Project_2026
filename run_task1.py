"""Run the Task 1 segmentation on every X-ray of a folder.

Usage:
    python run_task1.py                                   # Public_20/images -> Student_Output (method "model")
    python run_task1.py --method classic --out Student_Output_Classic
    python run_task1.py --images <Demo>/images --out Student_Output_Demo --steps Process_Steps_Demo

Methods:
    model   (default) statistical appearance/shape model + DP active contour  (shape_model.py)
            needs models/task1_shape_model.npz, built once by train_model.py
    classic purely image-driven: elliptical prior + DP active contour         (segmentation.py)

Output layout (what main.py / core.py expect):
    <out>/Capitate/<id>.npy, Scaphoid/<id>.npy, Lunate/<id>.npy   (H, W) uint8, values 0/1

Only the X-ray images are read here. Ground truth is NOT used.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from core import get_images, get_xray
from segmentation import BONES, segment_wrist

COLORS = {'Capitate': (65, 54, 236), 'Scaphoid': (87, 185, 25), 'Lunate': (230, 140, 30)}  # BGR


def _label(img: np.ndarray, text: str) -> np.ndarray:
    img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _u8(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def save_steps(out_dir: Path, image_id: str, gray: np.ndarray, masks: dict, dbg: dict, method: str) -> None:
    """One composite PNG per image: the main processing stages (report / demo material)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    smooth = np.clip(dbg['smooth'], 0, 255).astype(np.uint8)
    gx = cv2.Sobel(dbg['smooth'], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dbg['smooth'], cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.applyColorMap(_u8(np.hypot(gx, gy)), cv2.COLORMAP_INFERNO)
    canny = cv2.Canny(smooth, 20, 50)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for bone in BONES:
        cs, _ = cv2.findContours(masks[bone].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, cs, -1, COLORS[bone], 2, cv2.LINE_AA)
        c = dbg['centres'][bone]
        cv2.circle(overlay, (int(c[0]), int(c[1])), 4, COLORS[bone], -1)
    if method == 'model':
        loc = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for bone in BONES:
            cv2.polylines(loc, [dbg['prior'][bone].reshape(-1, 1, 2)], True, COLORS[bone], 1, cv2.LINE_AA)
            c = dbg['centres'][bone]
            cv2.drawMarker(loc, (int(c[0]), int(c[1])), COLORS[bone], cv2.MARKER_CROSS, 16, 2)
        t, s = dbg['global']
        cv2.putText(loc, f'scale={s:.2f}', (10, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        loc_title = '6 NCC template vote: centres + model shape'
    else:
        loc = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for bone in BONES:
            c = dbg['centres'][bone]
            cv2.drawMarker(loc, (int(c[0]), int(c[1])), COLORS[bone], cv2.MARKER_CROSS, 16, 2)
        loc_title = '6 constellation search: bone centres'
    # polar edge map + DP path for the three bones
    rows = []
    for bone in BONES:
        P, E = dbg['polar'][bone][0], dbg['polar'][bone][1]
        c = dbg['centres'][bone]
        pts = dbg['contours'][bone].astype(np.float64)
        radii = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        e = cv2.applyColorMap(_u8(E), cv2.COLORMAP_INFERNO)
        for k, r in enumerate(radii):
            cv2.circle(e, (int(round(r)), k), 1, (255, 255, 0), -1)
        rows.append(cv2.resize(e, (E.shape[1] * 2, E.shape[0] * 2), interpolation=cv2.INTER_NEAREST))
    polar = cv2.resize(np.vstack(rows), (325, 325))
    crop = (slice(162, 487), slice(162, 487))
    tiles = [
        _label(cv2.resize(gray, (325, 325)), '1 original'),
        _label(dbg['enhanced'][crop], '2 CLAHE (zoom)'),
        _label(smooth[crop], '3 Gaussian sigma=2 (zoom)'),
        _label(grad[crop], '4 Sobel |grad| (zoom)'),
        _label(canny[crop], '5 Canny edges (zoom)'),
        _label(cv2.resize(loc, (325, 325)), loc_title[:34]),
        _label(polar, '7 polar edge + DP path C/S/L'),
        _label(overlay[crop], '8 final segmentation (zoom)'),
    ]
    blank = np.zeros_like(tiles[0])
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8] if len(tiles) >= 8 else tiles[4:] + [blank])])
    cv2.imwrite(str(out_dir / f'{image_id}_steps.png'), grid)
    cv2.imwrite(str(out_dir / f'{image_id}_final.png'), overlay)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description='Task 1 carpal bone segmentation')
    ap.add_argument('--images', default=str(here / 'Public_20' / 'images'), help='folder of X-ray images')
    ap.add_argument('--out', default=str(here / 'Student_Output'), help='output root for .npy masks')
    ap.add_argument('--method', choices=('model', 'classic'), default='model')
    ap.add_argument('--model', default='', help='model .npz for --method model (default models/task1_shape_model.npz)')
    ap.add_argument('--steps', default='', help='optional folder to save processing-stage images')
    args = ap.parse_args()

    if args.method == 'model':
        from shape_model import DEFAULT_MODEL, load_model, segment_wrist_model
        model = load_model(args.model or DEFAULT_MODEL)
        run = lambda g: segment_wrist_model(g, model, return_debug=True)  # noqa: E731
    else:
        run = lambda g: segment_wrist(g, return_debug=True)  # noqa: E731

    images = get_images(args.images)
    out = Path(args.out)
    for bone in BONES:
        (out / bone).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for path in images:
        t = time.time()
        gray = get_xray(path)
        masks, dbg = run(gray)
        for bone in BONES:
            np.save(out / bone / f'{path.stem}.npy', masks[bone].astype(np.uint8))
        if args.steps:
            save_steps(Path(args.steps), path.stem, gray, masks, dbg, args.method)
        print(f'{path.name:>8s}  {time.time() - t:.1f}s', flush=True)
    print(f'Done ({args.method}): {len(images)} images -> {out}  ({time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()

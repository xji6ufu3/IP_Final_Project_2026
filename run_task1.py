"""Run the Task 1 segmentation on every X-ray of a folder.

Usage:
    python run_task1.py                                   # Public_20/images -> Student_Output
    python run_task1.py --images <Demo>/images --out Student_Output_Demo
    python run_task1.py --steps Process_Steps            # also save intermediate images

Output layout (what main.py / core.py expect):
    Student_Output/Capitate/<id>.npy, Scaphoid/<id>.npy, Lunate/<id>.npy
    each one a (H, W) uint8 array with values 0/1.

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


def save_steps(out_dir: Path, image_id: str, gray: np.ndarray, masks: dict, dbg: dict) -> None:
    """Save the main processing stages for the report / demo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    smooth = np.clip(dbg['smooth'], 0, 255).astype(np.uint8)
    canny = cv2.Canny(smooth, 20, 50)
    gx = cv2.Sobel(dbg['smooth'], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dbg['smooth'], cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad = np.clip(grad / (np.percentile(grad, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for bone in BONES:
        cs, _ = cv2.findContours(masks[bone].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, cs, -1, COLORS[bone], 2, cv2.LINE_AA)
        c = dbg['centres'][bone]
        cv2.circle(overlay, (int(c[0]), int(c[1])), 3, COLORS[bone], -1)
    tiles = {
        '1_original': gray,
        '2_clahe': dbg['enhanced'],
        '3_gaussian': smooth,
        '4_sobel_gradient': grad,
        '5_canny': canny,
        '6_final_overlay': overlay,
    }
    for name, img in tiles.items():
        cv2.imwrite(str(out_dir / f'{image_id}_{name}.png'), img)
    # polar edge maps with the DP path
    rows = []
    for bone in BONES:
        P, E, _ = dbg['polar'][bone]
        e = cv2.cvtColor(np.clip(E / E.max() * 255 if E.max() > 0 else E, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        p_img = cv2.cvtColor(np.clip(P, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        c = dbg['centres'][bone]
        pts = dbg['contours'][bone].astype(np.float64)
        radii = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        for k, r in enumerate(radii):
            cv2.circle(e, (int(round(r)), k), 1, COLORS[bone], -1)
            cv2.circle(p_img, (int(round(r)), k), 1, COLORS[bone], -1)
        rows.append(np.hstack([p_img, e]))
    polar = np.vstack(rows)
    polar = cv2.resize(polar, (polar.shape[1] * 2, polar.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_dir / f'{image_id}_7_polar_dp.png'), polar)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description='Task 1 carpal bone segmentation (traditional IP)')
    ap.add_argument('--images', default=str(here / 'Public_20' / 'images'), help='folder of X-ray images')
    ap.add_argument('--out', default=str(here / 'Student_Output'), help='output root for .npy masks')
    ap.add_argument('--steps', default='', help='optional folder to save intermediate images')
    args = ap.parse_args()

    images = get_images(args.images)
    out = Path(args.out)
    for bone in BONES:
        (out / bone).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for path in images:
        t = time.time()
        gray = get_xray(path)
        masks, dbg = segment_wrist(gray, return_debug=True)
        for bone in BONES:
            np.save(out / bone / f'{path.stem}.npy', masks[bone].astype(np.uint8))
        if args.steps:
            save_steps(Path(args.steps), path.stem, gray, masks, dbg)
        dx, dy, s = dbg['global']
        print(f'{path.name:>8s}  shift=({dx:+d},{dy:+d}) scale={s:.2f}  {time.time() - t:.1f}s', flush=True)
    print(f'Done: {len(images)} images -> {out}  ({time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()

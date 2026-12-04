"""Leave-one-out validation of the "model" method (honest estimate for unseen images).

For every image i: train the shape model on the other 19 annotated images,
segment image i, save the masks to Student_Output_LOO/ and score them.

Usage:
    python tools/loo_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import dice_score, get_images, get_xray  # noqa: E402
from segmentation import BONES  # noqa: E402
from shape_model import segment_wrist_model, train  # noqa: E402
from train_model import load_samples  # noqa: E402


def main() -> None:
    images_dir, gt_dir = ROOT / 'Public_20' / 'images', ROOT / 'Public_20' / 'GT'
    out = ROOT / 'Student_Output_LOO'
    for b in BONES:
        (out / b).mkdir(parents=True, exist_ok=True)
    rows = []
    for p in get_images(images_dir):
        model = train(load_samples(images_dir, gt_dir, exclude={p.stem}))
        masks = segment_wrist_model(get_xray(p), model)
        d = []
        for b in BONES:
            np.save(out / b / f'{p.stem}.npy', masks[b].astype(np.uint8))
            d.append(dice_score(masks[b].astype(bool), np.load(gt_dir / b / f'{p.stem}.npy').astype(bool)))
        rows.append(d)
        print(f'{p.stem:>3s}  ' + '  '.join(f'{b[:3]} {v:.4f}' for b, v in zip(BONES, d)), flush=True)
    D = np.array(rows)
    print('LOO mean  ' + '  '.join(f'{b[:3]} {v:.4f}' for b, v in zip(BONES, D.mean(0))) + f'  overall {D.mean():.4f}')


if __name__ == '__main__':
    main()

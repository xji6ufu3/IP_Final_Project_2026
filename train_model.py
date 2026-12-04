"""Build the statistical appearance/shape model used by `run_task1.py --method model`.

Usage:
    python train_model.py                                   # Public_20 -> models/task1_shape_model.npz
    python train_model.py --exclude 3 7                     # leave images out (for validation)

GT masks are read here ONLY to learn population statistics (mean templates,
mean bone offsets, mean radial shapes and PCA modes). No mask is stored.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from core import get_images, get_xray
from segmentation import BONES
from shape_model import DEFAULT_MODEL, save_model, train


def load_samples(images_dir, gt_dir, exclude=()):
    for p in get_images(images_dir):
        if p.stem in exclude:
            continue
        masks = {b: np.load(Path(gt_dir) / b / f'{p.stem}.npy').astype(bool) for b in BONES}
        yield get_xray(p), masks


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description='Train the Task 1 statistical shape model')
    ap.add_argument('--images', default=str(here / 'Public_20' / 'images'))
    ap.add_argument('--gt', default=str(here / 'Public_20' / 'GT'))
    ap.add_argument('--out', default=str(DEFAULT_MODEL))
    ap.add_argument('--exclude', nargs='*', default=[], help='image ids to leave out')
    args = ap.parse_args()
    model = train(load_samples(args.images, args.gt, set(args.exclude)))
    save_model(model, args.out)
    print(f'Model trained on {int(model["n_train"])} images -> {args.out}')


if __name__ == '__main__':
    main()

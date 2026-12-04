"""Dice evaluation of Student_Output against GT (same formula as the course GUI).

Usage:
    python evaluate.py                                  # Student_Output vs Public_20/GT
    python evaluate.py --pred Student_Output --gt Public_20/GT --csv task1_dice_scores.csv

GT is used here ONLY for scoring, never by the segmentation algorithm.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from core import BONES, evaluate_image, export_dice_csv, get_images


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description='Task 1 Dice evaluation')
    ap.add_argument('--images', default=str(here / 'Public_20' / 'images'))
    ap.add_argument('--gt', default=str(here / 'Public_20' / 'GT'))
    ap.add_argument('--pred', default=str(here / 'Student_Output'))
    ap.add_argument('--csv', default=str(here / 'task1_dice_scores.csv'))
    args = ap.parse_args()

    images = get_images(args.images)
    rows = [evaluate_image(p, args.gt, args.pred) for p in images]
    keys = [f'{b.lower()}_dice' for b in BONES] + ['mean_dice']
    print(f'{"image":>6s} ' + ' '.join(f'{b:>9s}' for b in BONES) + '      Mean  status')
    for r in rows:
        vals = ' '.join(f'{r[k]:9.4f}' if r[k] is not None else '      N/A' for k in keys)
        print(f'{r["image_id"]:>6s} {vals}  {r["status"]}')
    print('-' * 56)
    avg = []
    for k in keys:
        v = [r[k] for r in rows if r[k] is not None]
        avg.append(sum(v) / len(v) if v else float('nan'))
    print(f'{"mean":>6s} ' + ' '.join(f'{v:9.4f}' for v in avg))
    for k in keys[:3]:
        v = [r[k] for r in rows if r[k] is not None]
        if v:
            print(f'  {k:14s} min={min(v):.4f} max={max(v):.4f}')
    n = export_dice_csv(args.csv, images, args.gt, args.pred)
    print(f'CSV saved: {args.csv} ({n}/{len(images)} complete)')


if __name__ == '__main__':
    main()

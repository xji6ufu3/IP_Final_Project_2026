"""E3-E5: candidate selection rules (template-free), evaluated with cross-validation.

Unary score of a candidate contour (all features come from the image only):
    U = score_DP                     (mean edge energy along the DP contour)
      + w_g * GICOV / 30             (E3: gradient inverse coefficient of variation)
      + w_c * contrast / 10          (E4: inner band minus outer ring intensity)
      - w_p * pole_dist / 10         (self-consistency: DP pole vs. region centroid)
Selection:
    'independent' : each bone: argmax U - w_a * |c - nominal|^2 / 30^2
    'pictorial'   : E5, tree model Capitate -> {Scaphoid, Lunate}
                    root   : U_C - w_a * |c_C - nominal_C|^2 / 30^2
                    edges  : U_b - w_r * |c_b - c_C - s_C*(nom_b - nom_C)|^2 / sigma_r^2
                                 - w_s * log(s_b / s_C)^2 / 0.15^2
Nominal positions are the hand-set constants of segmentation.Params (no template).

Weights are chosen by 4-fold cross-validation (choose on 15 images, test on 5),
so the reported CV Dice is an honest estimate; the 'all' column (choose and test on
the same 20 images) is optimistic and given only for reference.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

NOM = {b: np.array(C.P.centres[b]) for b in C.BONES}
OUT = Path(__file__).resolve().parent / 'results'


def unary(d, w):
    f = d['feats']
    return d['score'] + w['g'] * f[:, 7] / 30 + w['c'] * f[:, 1] / 10 - w['p'] * f[:, 0] / 10


def centres(d):
    return d['feats'][:, 5:7]


def run_image(r, configs, mode, sig_r=20.0):
    """Return Dice[n_configs, 3] for one image."""
    out = np.zeros((len(configs), 3))
    if mode == 'pictorial':
        cC = centres(r['Capitate']); sC = r['Capitate']['cand'][:, 2]
        geo = {}
        for b in ('Scaphoid', 'Lunate'):
            cb = centres(r[b]); sb = r[b]['cand'][:, 2]
            off = NOM[b] - NOM['Capitate']
            px = cC[:, :1] + off[0] * sC[:, None]
            py = cC[:, 1:] + off[1] * sC[:, None]
            geo[b] = (((cb[None, :, 0] - px) ** 2 + (cb[None, :, 1] - py) ** 2) / sig_r ** 2).astype(np.float32), \
                (np.log(sb[None, :] / sC[:, None]) ** 2 / 0.15 ** 2).astype(np.float32)
    for k, w in enumerate(configs):
        if mode == 'independent':
            for j, b in enumerate(C.BONES):
                d = r[b]
                u = unary(d, w) - w['a'] * ((centres(d) - NOM[b]) ** 2).sum(1) / 900
                out[k, j] = d['dice'][int(np.argmax(u))]
        else:
            dC = r['Capitate']
            tot = unary(dC, w) - w['a'] * ((centres(dC) - NOM['Capitate']) ** 2).sum(1) / 900
            arg = {}
            for b in ('Scaphoid', 'Lunate'):
                M = unary(r[b], w)[None, :] - w['r'] * geo[b][0] - w['s'] * geo[b][1]
                arg[b] = M.argmax(1)
                tot = tot + M.max(1)
            jc = int(np.argmax(tot))
            out[k] = [dC['dice'][jc], r['Scaphoid']['dice'][arg['Scaphoid'][jc]], r['Lunate']['dice'][arg['Lunate'][jc]]]
    return out


def cross_validate(D, folds=4):
    """D: [n_images, n_configs, 3]. Choose config on train folds, evaluate on test fold."""
    n = D.shape[0]
    idx = np.arange(n)
    test_scores = np.zeros((n, 3))
    chosen = []
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        best = int(np.argmax(D[tr].mean(axis=(0, 2))))
        chosen.append(best)
        test_scores[te] = D[te, best]
    return test_scores, chosen


def main(variants=('gauss2', 'pm', 'multiscale', 'bilateral')):
    OUT.mkdir(exist_ok=True)
    grids = {
        'E0_score_only': dict(g=[0], c=[0], p=[0], a=[0.0, 0.05, 0.1, 0.2, 0.4], r=[0], s=[0]),
        'E3_gicov': dict(g=[0, 0.1, 0.3, 0.6], c=[0], p=[0], a=[0.05, 0.1, 0.2, 0.4], r=[0], s=[0]),
        'E4_region': dict(g=[0], c=[0, 0.1, 0.3, 0.6], p=[0, 0.1, 0.3], a=[0.05, 0.1, 0.2, 0.4], r=[0], s=[0]),
        'E5_pictorial': dict(g=[0, 0.3], c=[0, 0.3], p=[0, 0.1], a=[0.05, 0.1, 0.3], r=[0.05, 0.1, 0.3], s=[0, 0.1]),
    }
    summary = {}
    for variant in variants:
        res = C.build_cache(variant)
        for name, grid in grids.items():
            keys = list(grid)
            configs = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
            mode = 'pictorial' if name.startswith('E5') else 'independent'
            D = np.stack([run_image(res[i], configs, mode) for i in range(20)])
            cv, chosen = cross_validate(D)
            best_all = int(np.argmax(D.mean(axis=(0, 2))))
            key = f'{variant}/{name}'
            summary[key] = dict(
                cv_mean=float(cv.mean()), cv_per_bone=cv.mean(0).round(4).tolist(), cv_min_image=float(cv.mean(1).min()),
                all_mean=float(D[:, best_all].mean()), all_config=configs[best_all],
                fold_configs=[configs[c] for c in chosen], cv_per_image=cv.mean(1).round(4).tolist())
            print(f'{key:32s} CV {cv.mean():.4f} {cv.mean(0).round(4)}  min {cv.mean(1).min():.3f} | all {D[:, best_all].mean():.4f} {configs[best_all]}', flush=True)
    json.dump(summary, open(OUT / 'selection_experiments.json', 'w'), indent=1)


if __name__ == '__main__':
    main(tuple(sys.argv[1:]) or ('gauss2', 'pm', 'multiscale', 'bilateral'))

"""E7: star-shaped constellation with local deformation (template-free pictorial structure).

The classic method (segmentation.global_search) moves the three bones *rigidly* with one
shared (dx, dy, s). E7 keeps that shared constellation but lets every bone move a little
on its own:

    total(dx, dy, s) = sum_b  max_{|e| <= R, s' in N(s)}  [ U_b(dx+e_x, dy+e_y, s') - lam*|e|^2/R^2 ]
                       - w_a * |(dx, dy)|^2 / 30^2

The inner max is a grey-level dilation (max filter) of each bone's score map over the
candidate grid, i.e. the generalised distance transform of Felzenszwalb & Huttenlocher's
pictorial structures with a virtual root. U_b uses only image features (DP edge energy,
optionally GICOV and region contrast). Weights are chosen by 4-fold cross-validation.

Usage: python experiments/constellation_experiment.py [variant ...]
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import select_experiments as SE  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
NX, NY, NS = len(C.GRID_DX), len(C.GRID_DY), len(C.SCALES)
DX = np.array(list(C.GRID_DX), float)
DY = np.array(list(C.GRID_DY), float)


def grid(v):
    """Candidate vector (ordered dx, dy, s) -> array [NX, NY, NS]."""
    return v.reshape(NX, NY, NS)


def star_select(r, w):
    """Return {bone: flat candidate index} for one image and weight set w."""
    R = int(w['R'])                      # deformation radius in grid steps (6 px each)
    off = [(i, j) for i in range(-R, R + 1) for j in range(-R, R + 1)]
    msgs, args = {}, {}
    for b in C.BONES:
        U = grid(SE.unary(r[b], w))
        best = np.full(U.shape, -np.inf)
        barg = np.zeros(U.shape + (3,), int)
        for i, j in off:
            pen = w['lam'] * (i * i + j * j) / max(R, 1) ** 2
            for ds in (-1, 0, 1) if w['sfree'] else (0,):
                sh = np.full(U.shape, -np.inf)
                xs = slice(max(0, i), NX + min(0, i)); xd = slice(max(0, -i), NX + min(0, -i))
                ys = slice(max(0, j), NY + min(0, j)); yd = slice(max(0, -j), NY + min(0, -j))
                ss = slice(max(0, ds), NS + min(0, ds)); sd = slice(max(0, -ds), NS + min(0, -ds))
                sh[xd, yd, sd] = U[xs, ys, ss] - pen - (0.1 * abs(ds) if ds else 0)
                upd = sh > best
                best[upd] = sh[upd]
                barg[upd] = (i, j, ds)
        msgs[b], args[b] = best, barg
    shift = (DX[:, None, None] ** 2 + DY[None, :, None] ** 2) / 900
    tot = sum(msgs.values()) - w['a'] * shift
    ix, iy, iz = np.unravel_index(int(np.argmax(tot)), tot.shape)
    out = {}
    for b in C.BONES:
        i, j, ds = args[b][ix, iy, iz]
        out[b] = int(np.ravel_multi_index((ix + i, iy + j, iz + ds), (NX, NY, NS)))
    return out


def cross_validate_robust(D, folds=4, worst=3):
    """Risk-averse CV: on the training folds pick the config maximising
    0.5 * mean + 0.5 * mean-of-the-`worst`-images (penalises occasional collapses)."""
    n = D.shape[0]
    idx = np.arange(n)
    test_scores = np.zeros((n, 3))
    chosen = []
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        per = D[tr].mean(axis=2)                      # [n_train, n_configs]
        crit = 0.5 * per.mean(0) + 0.5 * np.sort(per, axis=0)[:worst].mean(0)
        best = int(np.argmax(crit))
        chosen.append(best)
        test_scores[te] = D[te, best]
    return test_scores, chosen


def main(variants):
    OUT.mkdir(exist_ok=True)
    grid_w = dict(g=[0, 0.3], c=[0, 0.3], p=[0, 0.1], a=[0.05, 0.2, 0.5], R=[0, 1, 2, 3],
                  lam=[0.05, 0.2], sfree=[0, 1])
    keys = list(grid_w)
    configs = [dict(zip(keys, v)) for v in itertools.product(*grid_w.values())]
    path = OUT / 'constellation_experiments.json'
    summary = json.load(open(path)) if path.is_file() else {}
    for variant in variants:
        res = C.build_cache(variant)
        D = np.zeros((20, len(configs), 3))
        for i in range(20):
            for k, w in enumerate(configs):
                sel = star_select(res[i], w)
                D[i, k] = [res[i][b]['dice'][sel[b]] for b in C.BONES]
        np.save(C.CACHE / f'E7_D_{variant}.npy', D)
        cv, chosen = SE.cross_validate(D)
        cvr, chosen_r = cross_validate_robust(D)
        best_all = int(np.argmax(D.mean(axis=(0, 2))))
        key = f'{variant}/E7_star'
        summary[key] = dict(
            cv_mean=float(cv.mean()), cv_per_bone=cv.mean(0).round(4).tolist(), cv_min_image=float(cv.mean(1).min()),
            all_mean=float(D[:, best_all].mean()), all_config=configs[best_all],
            fold_configs=[configs[c] for c in chosen], cv_per_image=cv.mean(1).round(4).tolist(),
            robust_cv_mean=float(cvr.mean()), robust_cv_per_bone=cvr.mean(0).round(4).tolist(),
            robust_cv_min_image=float(cvr.mean(1).min()), robust_fold_configs=[configs[c] for c in chosen_r],
            robust_cv_per_image=cvr.mean(1).round(4).tolist())
        print(f'{key:32s} robust-CV {cvr.mean():.4f} min {cvr.mean(1).min():.3f}', flush=True)
        print(f'{key:32s} CV {cv.mean():.4f} {cv.mean(0).round(4)}  min {cv.mean(1).min():.3f} | '
              f'all {D[:, best_all].mean():.4f} {configs[best_all]}', flush=True)
        json.dump(summary, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main(tuple(sys.argv[1:]) or ('gauss2',))

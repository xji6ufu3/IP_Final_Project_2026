"""E8: morphological active contours (template-free refinement of E7).

Re-implementation (numpy + OpenCV, no extra package) of the two morphological snakes of
Marquez-Neila, Baumela & Alvarez, "A morphological approach to curvature-based evolution
of curves and surfaces", IEEE TPAMI 36(1), 2014:

  * MorphGAC  - morphological geodesic active contour on the edge-stopping image
                g = 1 / sqrt(1 + alpha * |grad(G_sigma * I)|)   (balloon + attraction + SI/IS smoothing)
  * MorphACWE - morphological Chan-Vese (active contour without edges) inside a local ROI

Both start from the E7 (star constellation) contour of each bone, so they can only correct
the boundary locally. Evaluated on all 20 images with the E7 weights of each image's CV fold.

Usage: python experiments/morphsnake_experiment.py <variant>
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import constellation_experiment as E7  # noqa: E402
from core import dice_score, get_xray  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
_P = [np.eye(3, dtype=np.uint8), np.array([[0, 1, 0]] * 3, np.uint8),
      np.flipud(np.eye(3, dtype=np.uint8)), np.rot90(np.array([[0, 1, 0]] * 3, np.uint8))]


def _SI(u):   # sup of infs over 4 line elements
    return np.max([cv2.erode(u, k) for k in _P], 0)


def _IS(u):   # inf of sups
    return np.min([cv2.dilate(u, k) for k in _P], 0)


def curvature(u, n):
    for _ in range(n):
        u = _SI(_IS(u))
    for _ in range(n):
        u = _IS(_SI(u))
    return u


def morph_gac(g, u, iters, balloon, threshold, smoothing):
    gy, gx = np.gradient(g)
    k = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        if balloon > 0:
            aux = cv2.dilate(u, k)
        elif balloon < 0:
            aux = cv2.erode(u, k)
        if balloon:
            sel = g > threshold
            u = np.where(sel, aux, u)
        dy, dx = np.gradient(u.astype(np.float32))
        a = dx * gx + dy * gy
        u = np.where(a > 0, 1, np.where(a < 0, 0, u)).astype(np.uint8)
        u = curvature(u, smoothing)
    return u


def morph_acwe(img, u, iters, smoothing, lam1=1.0, lam2=1.0):
    for _ in range(iters):
        inside, outside = img[u > 0], img[u == 0]
        if inside.size == 0 or outside.size == 0:
            break
        c0, c1 = outside.mean(), inside.mean()
        dy, dx = np.gradient(u.astype(np.float32))
        mag = np.abs(dx) + np.abs(dy)
        aux = mag * (lam1 * (img - c1) ** 2 - lam2 * (img - c0) ** 2)
        u = np.where(aux < 0, 1, np.where(aux > 0, 0, u)).astype(np.uint8)
        u = curvature(u, smoothing)
    return u


SETTINGS = {
    'none': None,
    'gac_b+1_s1_i10': ('gac', dict(iters=10, balloon=1, threshold=0.6, smoothing=1)),
    'gac_b0_s1_i20': ('gac', dict(iters=20, balloon=0, threshold=0.6, smoothing=1)),
    'gac_b-1_s1_i10': ('gac', dict(iters=10, balloon=-1, threshold=0.6, smoothing=1)),
    'acwe_s1_i10': ('acwe', dict(iters=10, smoothing=1)),
    'acwe_s2_i20': ('acwe', dict(iters=20, smoothing=2)),
}


def run(args):
    i, variant, sel_cands = args
    gray = get_xray(C.DATA / 'images' / f'{i}.png')
    sm = C.smooth_variants(gray, variant)[0]
    gy, gx = np.gradient(cv2.GaussianBlur(sm, (0, 0), 1.0))
    g = 1.0 / np.sqrt(1.0 + 0.05 * np.hypot(gx, gy) ** 2)
    out = {}
    for name, cfg in SETTINGS.items():
        row = []
        for b in C.BONES:
            m0 = C.mask_of(sel_cands[b][0], sel_cands[b][1], gray.shape).astype(np.uint8)
            if cfg is not None:
                ys, xs = np.nonzero(m0)
                pad = 25
                y0, y1 = max(0, ys.min() - pad), min(gray.shape[0], ys.max() + pad)
                x0, x1 = max(0, xs.min() - pad), min(gray.shape[1], xs.max() + pad)
                u = m0[y0:y1, x0:x1].copy()
                if cfg[0] == 'gac':
                    u = morph_gac(g[y0:y1, x0:x1].astype(np.float32), u, **cfg[1])
                else:
                    u = morph_acwe(sm[y0:y1, x0:x1].astype(np.float32), u, **cfg[1])
                m = np.zeros_like(m0)
                m[y0:y1, x0:x1] = u
                n, lab, st, _ = cv2.connectedComponentsWithStats(m)
                if n > 1:                                          # keep the largest blob
                    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            else:
                m = m0
            row.append(dice_score(m.astype(bool), C.gt(b, i)))
        out[name] = row
    return i, out


def main(variant):
    summ = json.load(open(OUT / 'constellation_experiments.json'))[f'{variant}/E7_star']
    res = C.build_cache(variant)
    jobs = []
    for i in range(20):
        sel = E7.star_select(res[i], summ['fold_configs'][i % 4])
        jobs.append((i, variant, {b: (res[i][b], sel[b]) for b in C.BONES}))
    with Pool(4) as pool:
        R = dict(pool.map(run, jobs))
    path = OUT / 'morphsnake_experiments.json'
    allres = json.load(open(path)) if path.is_file() else {}
    for name in SETTINGS:
        D = np.array([R[i][name] for i in range(20)])
        print(f'{variant}/E7+{name:16s} mean {D.mean():.4f} per-bone {D.mean(0).round(4)} min-image {D.mean(1).min():.3f}', flush=True)
        allres[f'{variant}/E7_star+E8_{name}'] = dict(mean=float(D.mean()), per_bone=D.mean(0).round(4).tolist(),
                                                     per_image=D.mean(1).round(4).tolist())
    json.dump(allres, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'gauss2')

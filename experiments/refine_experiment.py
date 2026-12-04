"""E6: refine the selected candidates with a flexible elliptical prior (template-free).

Starting from the bone centres/scales picked by a selection rule (select_experiments.py),
search locally over
    centre offset  (-6, 0, +6) px in x and y
    ellipse angle  (-15, 0, +15) deg relative to the hand-set orientation
    aspect ratio   (0.85, 1.0, 1.15) (a*k, b/k, area kept)
and keep the contour with the best unary score (same image features as E3/E4).
Final mask = convex hull of the DP contour. Evaluated on all 20 images; the selection
weights come from each image's cross-validation fold, so the numbers stay honest.

Usage: python experiments/refine_experiment.py <variant> <experiment-name>
       (experiment-name: E0_score_only | E3_gicov | E4_region | E5_pictorial | E7_star)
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
import select_experiments as SE  # noqa: E402
import segmentation as S  # noqa: E402
from core import dice_score, get_xray  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
ANGLES = (-15, 0, 15)
ASPECTS = (0.85, 1.0, 1.15)
OFFS = (-6, 0, 6)


def prior_r(bone, theta, s, dang, k):
    a, b, ang = C.P.ellipses[bone]
    a, b = a * s * k, b * s / k
    t = theta - np.radians(ang + dang)
    return a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2)


def features(me, sm, c, r, shape):
    K = C.P.n_angles
    raw = me.raw(c)[np.arange(K), np.clip(r, 0, C.P.max_radius - 1)]
    gicov = raw.mean() / (raw.std() + 1e-3) * np.sqrt(K)
    pts = S.polygon(c, me.theta, r)
    m = S.fill_polygon(pts, shape).astype(bool)
    if m.sum() < 50:
        return None, 0, 0, 0
    ys, xs = np.nonzero(m)
    mu8 = m.astype(np.uint8)
    ring = (cv2.dilate(mu8, np.ones((9, 9))) > 0) & ~m
    inner = m & ~(cv2.erode(mu8, np.ones((9, 9))) > 0)
    return pts, gicov, sm[inner].mean() - sm[ring].mean(), np.hypot(xs.mean() - c[0], ys.mean() - c[1])


def refine_one(args):
    i, variant, picks, w = args
    gray = get_xray(C.DATA / 'images' / f'{i}.png')
    smooths = C.smooth_variants(gray, variant)
    me = C.MultiEdge(smooths)
    sm = smooths[0]
    out = {}
    for b in C.BONES:
        cx, cy, s = picks[b]
        cands = [(cx + ox, cy + oy, da, k) for ox in OFFS for oy in OFFS for da in ANGLES for k in ASPECTS]
        costs = []
        for x, y, da, k in cands:
            rp = prior_r(b, me.theta, s, da, k)[:, None]
            rr = me.r[None]
            prior = np.minimum(((rr - rp) / (C.P.prior_width * rp)) ** 2, C.P.prior_cap)
            costs.append(-me.edge((x, y)) + C.P.w_prior * prior - C.P.w_outward * rr / rp)
        rad, score = S.dp_closed_contour(np.stack(costs).astype(np.float32), C.P.max_step, C.P.w_smooth)
        best, best_u = None, -np.inf
        for (x, y, da, k), r, sc in zip(cands, rad, score):
            pts, g, con, pd = features(me, sm, (x, y), r, gray.shape)
            if pts is None:
                continue
            u = sc + w['g'] * g / 30 + w['c'] * con / 10 - w['p'] * pd / 10 - 0.02 * (abs(da) / 15 + abs(np.log(k)) / 0.15)
            if u > best_u:
                best_u, best = u, pts
        hull = cv2.convexHull(best).reshape(-1, 2)
        m = S.fill_polygon(hull, gray.shape).astype(bool)
        out[b] = dice_score(m, C.gt(b, i))
    return i, [out[b] for b in C.BONES]


def main(variant, exp):
    src = 'constellation_experiments.json' if exp.startswith('E7') else 'selection_experiments.json'
    summary = json.load(open(OUT / src))[f'{variant}/{exp}']
    res = C.build_cache(variant)
    mode = 'star' if exp.startswith('E7') else 'pictorial' if exp.startswith('E5') else 'independent'
    jobs = []
    for i in range(20):
        w = summary['fold_configs'][i % 4]          # the weights chosen without image i
        picks = pick(res[i], w, mode)
        jobs.append((i, variant, picks, w))
    with Pool(4) as pool:
        D = dict(pool.map(refine_one, jobs))
    D = np.array([D[i] for i in range(20)])
    before = np.array(summary['cv_per_image'])
    print(f'{variant}/{exp} + E6 refine: mean {D.mean():.4f} per-bone {D.mean(0).round(4)} min-image {D.mean(1).min():.3f} '
          f'(before {before.mean():.4f})')
    path = OUT / 'refine_experiments.json'
    allres = json.load(open(path)) if path.is_file() else {}
    allres[f'{variant}/{exp}+E6'] = dict(mean=float(D.mean()), per_bone=D.mean(0).round(4).tolist(),
                                          per_image=D.mean(1).round(4).tolist(), per_image_bone=D.round(4).tolist(),
                                          before_mean=float(before.mean()))
    json.dump(allres, open(path, 'w'), indent=1)


def pick(r, w, mode):
    """Re-run the selection with weights w and return {bone: (x, y, scale)}."""
    if mode == 'star':
        import constellation_experiment as E7
        sel = E7.star_select(r, w)
        return {b: tuple(float(v) for v in r[b]['cand'][sel[b]]) for b in C.BONES}
    if mode == 'independent':
        out = {}
        for b in C.BONES:
            d = r[b]
            u = SE.unary(d, w) - w['a'] * ((SE.centres(d) - SE.NOM[b]) ** 2).sum(1) / 900
            j = int(np.argmax(u))
            out[b] = tuple(float(v) for v in d['cand'][j])
        return out
    dC = r['Capitate']
    cC = SE.centres(dC); sC = dC['cand'][:, 2]
    tot = SE.unary(dC, w) - w['a'] * ((cC - SE.NOM['Capitate']) ** 2).sum(1) / 900
    arg = {}
    for b in ('Scaphoid', 'Lunate'):
        cb = SE.centres(r[b]); sb = r[b]['cand'][:, 2]
        off = SE.NOM[b] - SE.NOM['Capitate']
        px = cC[:, :1] + off[0] * sC[:, None]
        py = cC[:, 1:] + off[1] * sC[:, None]
        geo = ((cb[None, :, 0] - px) ** 2 + (cb[None, :, 1] - py) ** 2) / 20.0 ** 2
        M = SE.unary(r[b], w)[None, :] - w['r'] * geo - w['s'] * np.log(sb[None, :] / sC[:, None]) ** 2 / 0.15 ** 2
        arg[b] = M.argmax(1)
        tot = tot + M.max(1)
    jc = int(np.argmax(tot))
    out = {'Capitate': tuple(float(v) for v in dC['cand'][jc])}
    for b in ('Scaphoid', 'Lunate'):
        out[b] = tuple(float(v) for v in r[b]['cand'][arg[b][jc]])
    return out


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

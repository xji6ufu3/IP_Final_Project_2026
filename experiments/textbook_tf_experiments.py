"""B-group on the template-free pipeline (bilateral + E5 pictorial, CV baseline 0.8785).

New image features for each candidate contour (no GT, no template):
  ght  (Ch10) generalised Hough transform: Canny edge pixels vote for the centre of the
       bone's prior ellipse along their gradient direction, one accumulator per scale
  hu   (Ch11) Hu-moment distance between the candidate contour and the prior ellipse
  gran (Ch9)  granulometry: the wrist scale estimated from the pattern spectrum of the
       opened image (size distribution of bright blobs); penalises candidate scales far
       from it
  bayes(Ch12) Gaussian Bayes classifier ("good" candidate = Dice >= 0.85) on the feature
       vector, trained on the training folds only; log-likelihood ratio used as unary term
       (research comparison only - needs GT labels for training)
Selection: E5 pictorial tree (Capitate -> Scaphoid, Lunate); weights by 4-fold CV.

Usage: python experiments/textbook_tf_experiments.py [variant]
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import select_experiments as SE  # noqa: E402
import textbook_ops as O  # noqa: E402
from core import get_xray  # noqa: E402
import segmentation as S  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'


def ght_maps(sm, bone):
    """Accumulator per scale: votes for the ellipse centre from oriented Canny edges."""
    e8 = O._u8(sm)
    edges = cv2.Canny(e8, 10, 30, L2gradient=True) > 0
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    ys, xs = np.nonzero(edges)
    g = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-6
    nx, ny = -gx[ys, xs] / g, -gy[ys, xs] / g          # outward normal: bright -> dark
    a0, b0, ang = C.P.ellipses[bone]
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ux, uy = ca * nx + sa * ny, -sa * nx + ca * ny      # normal in the ellipse frame
    maps = {}
    for s in C.SCALES:
        a, b = a0 * s, b0 * s
        den = np.sqrt((a * ux) ** 2 + (b * uy) ** 2) + 1e-6
        px, py = a * a * ux / den, b * b * uy / den     # boundary point with that normal
        ox, oy = ca * px - sa * py, sa * px + ca * py
        cx, cy = np.round(xs - ox).astype(int), np.round(ys - oy).astype(int)
        ok = (cx >= 0) & (cx < sm.shape[1]) & (cy >= 0) & (cy < sm.shape[0])
        acc = np.zeros(sm.shape, np.float32)
        np.add.at(acc, (cy[ok], cx[ok]), 1.0)
        acc = cv2.GaussianBlur(acc, (0, 0), 4.0) / (2 * np.pi * np.sqrt((a * a + b * b) / 2)) * 100
        maps[s] = acc
    return maps


def hu_of(pts):
    h = cv2.HuMoments(cv2.moments(pts.astype(np.float32))).ravel()[:3]
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


def granulometry_scale(sm):
    """Ch9 granulometry: radius at which the opened-image 'surface area' drops fastest."""
    e = O._u8(sm)
    radii = np.arange(20, 62, 4)
    area = np.array([cv2.morphologyEx(e, cv2.MORPH_OPEN, O.disk(int(r))).astype(np.float64).sum() for r in radii])
    spec = -np.diff(area)
    return float(radii[int(np.argmax(spec))] + 2)


def features(args):
    i, variant, res_i = args
    gray = get_xray(C.DATA / 'images' / f'{i}.png')
    sm = C.smooth_variants(gray, variant)[0]
    th = np.linspace(0, 2 * np.pi, C.P.n_angles, endpoint=False)
    out = {'gran': granulometry_scale(sm)}
    for b in C.BONES:
        d = res_i[b]
        maps = ght_maps(sm, b)
        cand = d['cand']
        ght = np.array([maps[min(C.SCALES, key=lambda q: abs(q - s))][int(np.clip(round(y), 0, 649)), int(np.clip(round(x), 0, 649))]
                        for x, y, s in cand])
        a0, b0, ang = C.P.ellipses[b]
        ref = hu_of(S.polygon((0, 0), th, S.prior_radius(b, th, 1.0, C.P)))
        hu = np.array([np.abs(hu_of(S.polygon(c[:2], th, r.astype(float))) - ref).sum()
                       for c, r in zip(cand, d['rad'])])
        out[b] = dict(ght=ght.astype(np.float32), hu=hu.astype(np.float32))
    return i, out


def build(variant):
    f = C.CACHE / f'tbfeat_{variant}.pkl'
    if f.is_file():
        return pickle.load(open(f, 'rb'))
    res = C.build_cache(variant)
    with Pool(4) as p:
        F = dict(p.map(features, [(i, variant, res[i]) for i in range(20)]))
    pickle.dump(F, open(f, 'wb'))
    return F


def unary_ext(d, f, w, gran=None, bayes=None):
    u = SE.unary(d, w) + w.get('h', 0) * f['ght'] - w.get('m', 0) * f['hu']
    if w.get('q', 0) and gran is not None:
        u = u - w['q'] * np.log(d['cand'][:, 2] / gran) ** 2 / 0.1 ** 2
    if bayes is not None:
        u = u + w.get('y', 0) * bayes
    return u


def pictorial(r, F, w, extra=None):
    """E5 tree with extended unaries. extra: {bone: bayes llr array} or None."""
    g = F['gran'] / np.median([F['gran']]) if False else None
    ex = extra or {}
    dC = r['Capitate']
    cC = SE.centres(dC); sC = dC['cand'][:, 2]
    tot = unary_ext(dC, F['Capitate'], w, None, ex.get('Capitate')) \
        - w['a'] * ((cC - SE.NOM['Capitate']) ** 2).sum(1) / 900
    arg = {}
    for b in ('Scaphoid', 'Lunate'):
        cb = SE.centres(r[b]); sb = r[b]['cand'][:, 2]
        off = SE.NOM[b] - SE.NOM['Capitate']
        px = cC[:, :1] + off[0] * sC[:, None]
        py = cC[:, 1:] + off[1] * sC[:, None]
        geo = ((cb[None, :, 0] - px) ** 2 + (cb[None, :, 1] - py) ** 2) / 20.0 ** 2
        M = unary_ext(r[b], F[b], w, None, ex.get(b))[None, :] - w['r'] * geo \
            - w['s'] * np.log(sb[None, :] / sC[:, None]) ** 2 / 0.15 ** 2
        arg[b] = M.argmax(1)
        tot = tot + M.max(1)
    jc = int(np.argmax(tot))
    return [dC['dice'][jc], r['Scaphoid']['dice'][arg['Scaphoid'][jc]], r['Lunate']['dice'][arg['Lunate'][jc]]]


FEAT_IDX = [0, 1, 7]          # pole_dist, contrast, gicov


def featmat(d, f):
    return np.column_stack([d['score'], d['feats'][:, FEAT_IDX], f['ght'], f['hu'], np.log(d['feats'][:, 4] + 1)])


def bayes_llr(train_ids, res, F, b):
    """Gaussian Bayes classifier (Ch12): log p(x|good) - log p(x|bad), full covariances."""
    X = np.vstack([featmat(res[i][b], F[i][b]) for i in train_ids])
    y = np.concatenate([res[i][b]['dice'] >= 0.85 for i in train_ids])
    stats = []
    for cls in (True, False):
        Z = X[y == cls]
        mu = Z.mean(0); cov = np.cov(Z.T) + 1e-3 * np.eye(Z.shape[1])
        stats.append((mu, np.linalg.inv(cov), np.linalg.slogdet(cov)[1]))

    def llr(Xt):
        out = []
        for mu, ic, ld in stats:
            dd = Xt - mu
            out.append(-0.5 * np.einsum('ij,jk,ik->i', dd, ic, dd) - 0.5 * ld)
        return np.clip(out[0] - out[1], -50, 50) / 10
    return llr


def main(variant='bilateral'):
    res = C.build_cache(variant)
    F = build(variant)
    base = dict(g=[0, 0.3], c=[0], p=[0], a=[0.1, 0.3], r=[0.3], s=[0.1])
    grids = {
        'E5_baseline': dict(base),
        'E5+GHT(Ch10)': dict(base, h=[0.1, 0.3, 1.0, 3.0]),
        'E5+Hu(Ch11)': dict(base, m=[0.1, 0.3, 1.0, 3.0]),
        'E5+GHT+Hu': dict(base, h=[0.1, 0.3, 1.0, 3.0], m=[0.1, 0.3, 1.0]),
    }
    summary = {}
    for name, grid in grids.items():
        keys = list(grid)
        configs = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
        D = np.array([[pictorial(res[i], F[i], w) for w in configs] for i in range(20)])
        cv, chosen = SE.cross_validate(D)
        best_all = int(np.argmax(D.mean(axis=(0, 2))))
        print(f'{variant}/{name:20s} CV {cv.mean():.4f} {cv.mean(0).round(4)} min {cv.mean(1).min():.3f} | '
              f'all {D[:, best_all].mean():.4f} {configs[best_all]}', flush=True)
        summary[f'{variant}/{name}'] = dict(cv_mean=float(cv.mean()), cv_per_bone=cv.mean(0).round(4).tolist(),
                                            cv_min_image=float(cv.mean(1).min()), all_mean=float(D[:, best_all].mean()),
                                            all_config=configs[best_all], fold_configs=[configs[c] for c in chosen],
                                            cv_per_image=cv.mean(1).round(4).tolist())
    # Ch12 Bayes: classifier trained inside each training fold, weight y chosen inside the fold too
    idx = np.arange(20)
    cvD = np.zeros((20, 3))
    for f in range(4):
        te = idx[f::4]; tr = np.setdiff1d(idx, te)
        llr = {b: bayes_llr(tr, res, F, b) for b in C.BONES}
        ex = {i: {b: llr[b](featmat(res[i][b], F[i][b])) for b in C.BONES} for i in range(20)}
        configs = [dict(g=0, c=0, p=0, a=a, r=0.3, s=0.1, y=y) for a in (0.1, 0.3) for y in (0.3, 1, 3, 10)]
        Dtr = np.array([[pictorial(res[i], F[i], w, ex[i]) for w in configs] for i in tr])
        wbest = configs[int(np.argmax(Dtr.mean(axis=(0, 2))))]
        for i in te:
            cvD[i] = pictorial(res[i], F[i], wbest, ex[i])
    print(f'{variant}/E5+Bayes(Ch12)        CV {cvD.mean():.4f} {cvD.mean(0).round(4)} min {cvD.mean(1).min():.3f}')
    summary[f'{variant}/E5+Bayes(Ch12)'] = dict(cv_mean=float(cvD.mean()), cv_per_bone=cvD.mean(0).round(4).tolist(),
                                                cv_min_image=float(cvD.mean(1).min()),
                                                cv_per_image=cvD.mean(1).round(4).tolist())
    gr = [F[i]['gran'] for i in range(20)]
    print('granulometry radius per image:', gr)
    path = OUT / 'textbook_templatefree_experiments.json'
    allres = json.load(open(path)) if path.is_file() else {}
    allres.update(summary)
    json.dump(allres, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main(*(sys.argv[1:] or ['bilateral']))

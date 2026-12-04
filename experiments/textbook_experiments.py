"""B-group on the atlas pipeline (leave-one-out atlas, baseline 0.9288).

  prep   replace CLAHE+Gaussian by a textbook pre-processing (Ch3/4/5/7/9); the LOO atlas
         is rebuilt with the same pre-processing, so templates and image always match
  edge   replace the radial-derivative edge map by Sobel / morphological gradient /
         Canny / LoG (Ch9/10); only the bright-inside -> dark-outside polarity is kept
  post   post-process the LOO masks: Fourier-descriptor smoothing (Ch11), opening/closing
         (Ch9), GrabCut graph cut, marker-controlled watershed, region growing,
         k-means (Ch10)

Usage: python experiments/textbook_experiments.py prep|edge|post
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_tools as T  # noqa: E402
import textbook_ops as O  # noqa: E402
from carpal_atlas import AtlasParams, _dp_with_prior, locate  # noqa: E402
from core import dice_score, get_xray  # noqa: E402
from segmentation import BONES, Params as EdgeParams, PolarEdge, fill_polygon, polygon  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
GRAYS = [get_xray(T.DATA / 'images' / f'{i}.png') for i in range(20)]
O.set_reference_histogram(GRAYS)     # unlabeled images only (no GT)

PREPS = {
    'gamma_0.7': lambda g: O.gamma(g, 0.7),
    'gamma_1.5': lambda g: O.gamma(g, 1.5),
    'hist_spec': lambda g: O.hist_specification(g),
    'hist_spec+clahe': lambda g: O.hist_specification(g, clahe=True),
    'global_hist_eq': O.global_equalization,
    'unsharp_k1': lambda g: O.unsharp(g, 1.0),
    'highboost_k2': lambda g: O.unsharp(g, 2.0),
    'median5': O.median_then,
    'homomorphic': O.homomorphic,
    'butterworth_hfe': O.high_freq_emphasis,
    'adaptive_median': O.adaptive_median,
    'wiener5': O.wiener,
    'haar_denoise': O.haar_denoise,
    'tophat_r40': O.tophat,
    'open_close_rec': O.open_close_by_reconstruction,
}
T.PREPROCESSORS.update(PREPS)


class MapEdge(PolarEdge):
    """Polar edge from an arbitrary 2-D edge-strength map, keeping only the outward
    bright->dark polarity measured on the smoothed image."""

    def __init__(self, smooth, emap, p):
        super().__init__(smooth, p)
        self.E = (emap / (np.percentile(emap, 99) + 1e-6)).astype(np.float32)

    def edge(self, centre):
        X = (centre[0] + self.cos * self.r[None]).astype(np.float32)
        Y = (centre[1] + self.sin * self.r[None]).astype(np.float32)
        Ep = cv2.remap(self.E, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        P = self.unwrap(centre)
        k = self.p.deriv_step
        d = np.zeros_like(P)
        d[:, k:-k] = P[:, 2 * k:] - P[:, :-2 * k]
        return np.minimum(Ep * 1.2 * (d < 0), self.p.edge_cap)


EDGES = {
    'sobel': lambda g, sm: O.sobel_map(sm),
    'morph_gradient': lambda g, sm: O.morph_gradient(sm),
    'canny': lambda g, sm: O.canny_map(sm),
    'log_sigma3': lambda g, sm: O.log_map(g, 3.0),
    'radial+canny': None,          # average of the default edge and Canny
}


def segment(i, prep='default', edge='radial', ap=None):
    ap = ap or AtlasParams()
    ep = EdgeParams()
    atlas = T.build_atlas(tuple(j for j in range(20) if j != i), prep)
    gray = GRAYS[i]
    sm = T.smooth_image(gray, prep)
    if edge == 'radial':
        pe = PolarEdge(sm, ep)
    elif edge == 'radial+canny':
        pe0, pe1 = PolarEdge(sm, ep), MapEdge(sm, O.canny_map(sm), ep)
        pe = pe0
        pe.edge = lambda c: 0.5 * (pe0.__class__.edge(pe0, c) + pe1.edge(c))
    else:
        pe = MapEdge(sm, EDGES[edge](gray, sm), ep)
    t, s, cents, _ = locate(sm, atlas, ap)
    out = {}
    for b in BONES:
        rp = atlas[f'{b}_radius'] * s
        rad = _dp_with_prior(pe, cents[b], rp, ap)
        a = ap.alpha[b]
        out[b] = polygon(cents[b], pe.theta, a * rad + (1 - a) * rp)
    return out, sm


def job_prep(args):
    i, prep, edge = args
    cont, _ = segment(i, prep, edge)
    return [dice_score(fill_polygon(cont[b], (650, 650)).astype(bool), T.gt(b, i)) for b in BONES]


def report(name, D, store):
    D = np.asarray(D)
    print(f'{name:34s} {D.mean():.4f} {D.mean(0).round(4)} min-image {D.mean(1).min():.3f}', flush=True)
    store[name] = dict(mean=float(D.mean()), per_bone=D.mean(0).round(4).tolist(), per_image=D.mean(1).round(4).tolist())


def save(store):
    OUT.mkdir(exist_ok=True)
    path = OUT / 'textbook_atlas_experiments.json'
    allres = json.load(open(path)) if path.is_file() else {}
    allres.update(store)
    json.dump(allres, open(path, 'w'), indent=1)


def run_prep():
    store = {}
    with Pool(4) as pool:
        for prep in PREPS:
            report(f'prep/{prep}', pool.map(job_prep, [(i, prep, 'radial') for i in range(20)]), store)
            save(store)


def run_edge():
    store = {}
    with Pool(4) as pool:
        for edge in EDGES:
            report(f'edge/{edge}', pool.map(job_prep, [(i, 'default', edge) for i in range(20)]), store)
            save(store)


# ---------------------------------------------------------------- post-processing (Ch9-11)
def post_ops(cont, sm, gray):
    """Return {name: {bone: mask}} for every post-processing variant."""
    shape = (650, 650)
    base = {b: fill_polygon(cont[b], shape) for b in BONES}
    e8 = O.CLAHE.apply(gray)
    out = {'none': base}
    for keep in (4, 6, 8, 12):
        out[f'fourier_keep{keep}'] = {b: fill_polygon(O.fourier_smooth(cont[b], keep), shape) for b in BONES}
    for r in (3, 7):
        out[f'open_close_r{r}'] = {b: cv2.morphologyEx(cv2.morphologyEx(base[b], cv2.MORPH_OPEN, O.disk(r)),
                                                       cv2.MORPH_CLOSE, O.disk(r)) for b in BONES}
    for band in (5, 10):
        gc = {}
        for b in BONES:
            m = base[b]
            gm = np.full(shape, cv2.GC_BGD, np.uint8)
            gm[cv2.dilate(m, O.disk(band)) > 0] = cv2.GC_PR_BGD
            gm[m > 0] = cv2.GC_PR_FGD
            gm[cv2.erode(m, O.disk(band)) > 0] = cv2.GC_FGD
            bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
            try:
                cv2.grabCut(cv2.cvtColor(e8, cv2.COLOR_GRAY2BGR), gm, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
                gc[b] = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
            except cv2.error:
                gc[b] = m
        out[f'grabcut_band{band}'] = gc
    # marker-controlled watershed on the gradient (exclusive labels) and an overlap-keeping version
    markers = np.zeros(shape, np.int32)
    union = np.zeros(shape, np.uint8)
    for k, b in enumerate(BONES, 1):
        union |= base[b]
    others = {b: sum(base[o] for o in BONES if o != b) for b in BONES}
    for k, b in enumerate(BONES, 1):
        core = (cv2.erode(base[b], O.disk(10)) > 0) & (others[b] == 0)
        markers[core] = k
    markers[cv2.dilate(union, O.disk(15)) == 0] = 4
    grad = O.morph_gradient(sm)
    ws = cv2.watershed(cv2.cvtColor(O._u8(grad), cv2.COLOR_GRAY2BGR), markers.copy())
    out['watershed_exclusive'] = {b: (ws == k).astype(np.uint8) for k, b in enumerate(BONES, 1)}
    out['watershed+overlap'] = {b: ((ws == k) | ((base[b] > 0) & (others[b] > 0))).astype(np.uint8)
                                for k, b in enumerate(BONES, 1)}
    # region growing inside a band: pixels whose intensity is within mean +- k*std of the seed
    for kk in (1.5, 2.5):
        rg = {}
        for b in BONES:
            seed = cv2.erode(base[b], O.disk(10)) > 0
            if seed.sum() < 20:
                rg[b] = base[b]; continue
            mu, sd = sm[seed].mean(), sm[seed].std()
            allowed = (np.abs(sm - mu) <= kk * sd) & (cv2.dilate(base[b], O.disk(10)) > 0)
            n, lab = cv2.connectedComponents((allowed | seed).astype(np.uint8))
            ids = np.unique(lab[seed]); ids = ids[ids > 0]
            g = np.isin(lab, ids).astype(np.uint8)
            rg[b] = cv2.morphologyEx(g, cv2.MORPH_CLOSE, O.disk(5))
        out[f'region_grow_k{kk}'] = rg
    # 2-class k-means on intensity inside the bone's bounding box (+margin)
    km = {}
    for b in BONES:
        ys, xs = np.nonzero(base[b])
        y0, y1, x0, x1 = max(0, ys.min() - 15), ys.max() + 15, max(0, xs.min() - 15), xs.max() + 15
        roi = sm[y0:y1, x0:x1].reshape(-1, 1).astype(np.float32)
        _, lab, cen = cv2.kmeans(roi, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                                 cv2.KMEANS_PP_CENTERS)
        fg = (lab.reshape(y1 - y0, x1 - x0) == int(np.argmax(cen))).astype(np.uint8)
        m = np.zeros(shape, np.uint8); m[y0:y1, x0:x1] = fg
        m &= cv2.dilate(base[b], O.disk(8))
        n, labc, st, _ = cv2.connectedComponentsWithStats(m)
        km[b] = (labc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) if n > 1 else base[b]
    out['kmeans2'] = km
    return out


def job_post(i):
    cont, sm = segment(i)
    res = post_ops(cont, sm, GRAYS[i])
    return {k: [dice_score(v[b].astype(bool), T.gt(b, i)) for b in BONES] for k, v in res.items()}


def run_post():
    with Pool(4) as pool:
        R = pool.map(job_post, range(20))
    store = {}
    for k in R[0]:
        report(f'post/{k}', [r[k] for r in R], store)
    save(store)


if __name__ == '__main__':
    {'prep': run_prep, 'edge': run_edge, 'post': run_post}[sys.argv[1]]()

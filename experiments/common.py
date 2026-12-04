"""Shared tools for the template-free experiments (research code).

For every image, bone and pre-processing variant, a dense set of candidate
contours is generated with the classic DP active contour (segmentation.py):
candidate centre on a 6-px grid, 5 shape-prior scales. For each candidate we
store image features (edge energy, GICOV, region contrast, ...) and - for
offline evaluation ONLY - its Dice against the GT. Selection rules are then
compared on these candidate sets; no rule is ever allowed to look at Dice.
"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import segmentation as S  # noqa: E402
from core import dice_score, get_xray  # noqa: E402

DATA = ROOT / 'Public_20'
CACHE = Path(__file__).resolve().parent / 'cache'
BONES = S.BONES
SCALES = (0.85, 0.95, 1.05, 1.15, 1.25)
GRID_DX = range(-60, 61, 6)
GRID_DY = range(-72, 61, 6)
P = S.Params()


def gt(bone, i):
    return np.load(DATA / 'GT' / bone / f'{i}.npy').astype(bool)


def perona_malik(img: np.ndarray, n_iter=15, kappa=12.0, lam=0.2) -> np.ndarray:
    """Perona-Malik anisotropic diffusion (exponential conductance)."""
    u = img.astype(np.float32).copy()
    for _ in range(n_iter):
        dn = np.roll(u, -1, 0) - u
        ds = np.roll(u, 1, 0) - u
        de = np.roll(u, -1, 1) - u
        dw = np.roll(u, 1, 1) - u
        u += lam * sum(np.exp(-(d / kappa) ** 2) * d for d in (dn, ds, de, dw))
    return u


def smooth_variants(gray: np.ndarray, variant: str) -> list[np.ndarray]:
    """Return one or more smoothed images; their radial edges are averaged."""
    enh = cv2.createCLAHE(P.clahe_clip, (P.clahe_tiles, P.clahe_tiles)).apply(gray).astype(np.float32)
    if variant == 'gauss2':
        return [cv2.GaussianBlur(enh, (0, 0), 2.0)]
    if variant == 'pm':
        return [cv2.GaussianBlur(perona_malik(enh), (0, 0), 1.0)]
    if variant == 'multiscale':
        return [cv2.GaussianBlur(enh, (0, 0), s) for s in (1.5, 2.5, 3.5)]
    if variant == 'bilateral':
        return [cv2.bilateralFilter(enh, 9, 25, 5)]
    raise ValueError(variant)


class MultiEdge:
    """Radial edge map averaged over several smoothed images."""

    def __init__(self, smooths):
        self.pes = [S.PolarEdge(s, P) for s in smooths]
        self.theta, self.r, self.p = self.pes[0].theta, self.pes[0].r, P

    def raw(self, c):
        """Signed outward derivative (positive = bright inside -> dark outside)."""
        out = []
        for pe in self.pes:
            Pp = pe.unwrap(c)
            k = P.deriv_step
            d = np.zeros_like(Pp)
            d[:, k:-k] = (Pp[:, 2 * k:] - Pp[:, :-2 * k]) / (2 * k)
            out.append(-d)
        return np.mean(out, 0)

    def edge(self, c):
        return np.minimum(np.maximum(0.0, self.raw(c)) / P.edge_norm, P.edge_cap)


def cost_for(me: MultiEdge, bone, c, s):
    rp = S.prior_radius(bone, me.theta, s, P)[:, None]
    r = me.r[None]
    prior = np.minimum(((r - rp) / (P.prior_width * rp)) ** 2, P.prior_cap)
    return -me.edge(c) + P.w_prior * prior - P.w_outward * r / rp


def candidates(args):
    i, variant = args
    gray = get_xray(DATA / 'images' / f'{i}.png')
    smooths = smooth_variants(gray, variant)
    me = MultiEdge(smooths)
    sm = smooths[0]
    K = P.n_angles
    out = {}
    for b in BONES:
        G = gt(b, i)
        cx, cy = P.centres[b]
        cand = [(cx + dx, cy + dy, s) for dx in GRID_DX for dy in GRID_DY for s in SCALES]
        costs = np.stack([cost_for(me, b, c[:2], c[2]) for c in cand]).astype(np.float32)
        rad, score = S.dp_closed_contour(costs, P.max_step, P.w_smooth)
        feats, dices = [], []
        for (x, y, s), r in zip(cand, rad):
            raw = me.raw((x, y))[np.arange(K), np.clip(r, 0, P.max_radius - 1)]
            gicov = raw.mean() / (raw.std() + 1e-3) * np.sqrt(K)
            pts = S.polygon((x, y), me.theta, r)
            m = S.fill_polygon(pts, gray.shape).astype(bool)
            n = m.sum()
            if n < 50:
                feats.append([0] * 9); dices.append(0.0); continue
            ys, xs = np.nonzero(m)
            mu8 = m.astype(np.uint8)
            ring = (cv2.dilate(mu8, np.ones((9, 9))) > 0) & ~m
            inner = m & ~(cv2.erode(mu8, np.ones((9, 9))) > 0)
            feats.append([np.hypot(xs.mean() - x, ys.mean() - y), sm[inner].mean() - sm[ring].mean(),
                          sm[m].mean(), sm[m].std(), n, xs.mean(), ys.mean(), gicov, (raw > 0).mean()])
            dices.append(dice_score(m, G))
        out[b] = dict(cand=np.array(cand, np.float32), rad=rad.astype(np.int16), score=score.astype(np.float32),
                      feats=np.array(feats, np.float32), dice=np.array(dices, np.float32))
    return i, out


FEATS = ['pole_dist', 'contrast', 'mean_in', 'std_in', 'area', 'cx', 'cy', 'gicov', 'pos_frac']


def build_cache(variant: str, workers: int = 4) -> dict:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f'cands_{variant}.pkl'
    if f.is_file():
        return pickle.load(open(f, 'rb'))
    with Pool(workers) as pool:
        res = dict(pool.map(candidates, [(i, variant) for i in range(20)]))
    pickle.dump(res, open(f, 'wb'))
    return res


def mask_of(res_i_b, j, shape=(650, 650)):
    c = res_i_b['cand'][j]
    th = np.linspace(0, 2 * np.pi, P.n_angles, endpoint=False)
    pts = S.polygon(c[:2], th, res_i_b['rad'][j].astype(float))
    hull = cv2.convexHull(pts).reshape(-1, 2)
    return S.fill_polygon(hull, shape).astype(bool)

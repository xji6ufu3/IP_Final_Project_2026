"""Task 1 - method "atlas": template matching + active contour with a reference atlas.

Image-processing only (no learning at run time, no GT access):

  1. CLAHE + Gaussian low-pass                         (segmentation.preprocess)
  2. Multi-scale normalised cross-correlation (NCC) template matching:
       - one reference template of the whole carpal region
       - one reference template per bone (Capitate / Scaphoid / Lunate)
  3. Part-based vote (pictorial structures): each bone's NCC map is
     max-filtered (grey-level dilation) and shifted by the bone's reference
     offset, then added to the whole-carpus NCC map; the maximum over
     position and scale locates the carpus
  4. Each bone centre is refined inside a small window of its own NCC map
  5. Boundary: polar unwrapping, radial derivative edge map and a closed
     optimal contour by dynamic programming (discrete snake), using the
     bone's reference shape r(theta) (scaled) as the shape prior
  6. Final radius = alpha * image contour + (1 - alpha) * reference shape,
     polygon filling -> binary mask

The reference atlas (atlas/carpal_atlas.npz) holds fixed data:
3+1 grey-level templates, 3 bone offsets and 3 reference shapes r(theta).
It was prepared once, offline, as the average of the annotated Public_20
cases (see docs/Task1_Report.md); it contains no mask and is never updated
from the image being segmented.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from segmentation import BONES, Params as EdgeParams, PolarEdge, dp_closed_contour, fill_polygon, polygon, preprocess

DEFAULT_ATLAS = Path(__file__).resolve().parent / 'atlas' / 'carpal_atlas.npz'


@dataclass
class AtlasParams:
    tmpl_half: tuple = (150, 170)          # whole-carpus template half width / height
    bone_half: int = 75                    # bone template half size
    scales: tuple = tuple(np.round(np.arange(0.80, 1.36, 0.05), 2))
    vote_radius: int = 10                  # max-filter (dilation) radius for the part vote [px]
    w_global: float = 1.0
    w_bone: float = 1.0
    refine_win: int = 12                   # per-bone NCC refinement window [px]
    prior_width: float = 0.25              # DP shape-prior width (relative to the radius)
    w_prior: float = 0.30
    alpha: dict = field(default_factory=lambda: {'Capitate': 0.3, 'Scaphoid': 0.6, 'Lunate': 0.7})


def load_atlas(path: str | Path = DEFAULT_ATLAS) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _centre_map(img: np.ndarray, tm: np.ndarray, hw: int, hh: int) -> np.ndarray:
    """NCC response indexed by the template centre (-1 where undefined)."""
    r = cv2.matchTemplate(img, tm, cv2.TM_CCOEFF_NORMED)
    out = np.full(img.shape, -1.0, np.float32)
    out[hh:hh + r.shape[0], hw:hw + r.shape[1]] = r
    return out


def _shift(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """out(x, y) = m(x + dx, y + dy), -1 outside."""
    out = np.full_like(m, -1.0)
    H, W = m.shape
    out[max(0, -dy):min(H, H - dy), max(0, -dx):min(W, W - dx)] = \
        m[max(0, dy):min(H, H + dy), max(0, dx):min(W, W + dx)]
    return out


def locate(smooth: np.ndarray, atlas: dict, ap: AtlasParams):
    """Multi-scale NCC + part vote. Returns (carpus centre, scale, bone centres, vote map)."""
    HW, HH = ap.tmpl_half
    h = ap.bone_half
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ap.vote_radius + 1,) * 2)
    best = (-np.inf, None)
    for s in ap.scales:
        img = cv2.resize(smooth, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
        if img.shape[0] < 2 * HH + 1 or img.shape[1] < 2 * HW + 1:
            continue
        vote = ap.w_global * _centre_map(img, atlas['tmpl'], HW, HH)
        maps = {}
        for b in BONES:
            cm = _centre_map(img, atlas[f'{b}_tmpl'], h, h)
            maps[b] = cm
            o = np.round(atlas[f'{b}_offset']).astype(int)
            vote = vote + ap.w_bone * _shift(cv2.dilate(cm, ker), int(o[0]), int(o[1]))
        y, x = np.unravel_index(int(np.argmax(vote)), vote.shape)
        if vote[y, x] > best[0]:
            best = (vote[y, x], (x, y, s, maps, vote))
    x, y, s, maps, vote = best[1]
    cents = {}
    W = ap.refine_win
    for b in BONES:
        o = np.round(atlas[f'{b}_offset']).astype(int)
        cx, cy = x + o[0], y + o[1]
        y0, x0 = max(0, cy - W), max(0, cx - W)
        sub = maps[b][y0:cy + W + 1, x0:cx + W + 1]
        if sub.size == 0:
            cents[b] = np.array([cx, cy], float) * s
            continue
        yy, xx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cents[b] = np.array([x0 + xx, y0 + yy], float) * s
    return np.array([x, y], float) * s, float(s), cents, vote


def _dp_with_prior(pe: PolarEdge, centre, rp: np.ndarray, ap: AtlasParams) -> np.ndarray:
    r = pe.r[None]
    rp = np.maximum(rp, 5.0)[:, None]
    cost = -pe.edge(centre) + ap.w_prior * np.minimum(((r - rp) / (ap.prior_width * rp)) ** 2, 4.0)
    rad, _ = dp_closed_contour(cost[None].astype(np.float32), pe.p.max_step, pe.p.w_smooth)
    return rad[0].astype(float)


def segment_wrist_atlas(gray: np.ndarray, atlas: dict, ap: AtlasParams | None = None,
                        ep: EdgeParams | None = None, return_debug: bool = False):
    """Segment the three carpal bones. Returns {bone: uint8 mask (0/1)}."""
    ap = ap or AtlasParams()
    ep = ep or EdgeParams()
    enhanced, smooth = preprocess(gray, ep)
    pe = PolarEdge(smooth, ep)
    t, s, cents, vote = locate(smooth, atlas, ap)
    masks, dbg = {}, {'enhanced': enhanced, 'smooth': smooth, 'global': (t, s), 'centres': cents,
                      'contours': {}, 'polar': {}, 'vote': vote, 'prior': {}}
    for b in BONES:
        c = cents[b]
        rp = atlas[f'{b}_radius'] * s
        rad = _dp_with_prior(pe, c, rp, ap)
        a = ap.alpha[b]
        pts = polygon(c, pe.theta, a * rad + (1 - a) * rp)
        masks[b] = fill_polygon(pts, gray.shape[:2])
        if return_debug:
            dbg['contours'][b] = pts
            dbg['prior'][b] = polygon(c, pe.theta, rp)
            dbg['polar'][b] = (pe.unwrap(c), pe.edge(c), rad)
    return (masks, dbg) if return_debug else masks

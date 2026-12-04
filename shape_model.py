"""Task 1 - method "model": statistical appearance + shape model of the carpus.

Classical model-based segmentation (no neural network):

  TRAINING (train_model.py, done once on the annotated Public_20 set)
    * scale-normalise every training image by the size of its three bones
    * mean appearance templates (after CLAHE + Gaussian):
        - one template of the whole carpal region
        - one template per bone (Capitate / Scaphoid / Lunate)
    * mean geometry: offset of every bone centre from the carpal centre
    * mean radial shape r(theta) of every bone (+ PCA shape modes)
    Everything is stored in a small .npz file; no GT mask is stored.

  PREDICTION (segment_wrist_model, only the X-ray is given)
    1. CLAHE + Gaussian (same as segmentation.py)
    2. Multi-scale normalised cross-correlation (NCC) template matching.
       A pictorial-structures vote combines the whole-carpus template with the
       three bone templates (each one max-filtered and shifted by its mean
       offset), so all three bones must agree on the position and scale.
    3. Each bone centre is refined inside a small window of its own NCC map.
    4. Boundary: closed optimal contour by dynamic programming on the polar
       edge map (segmentation.py), with the learned mean shape as prior;
       optionally projected onto the PCA shape space (Active Shape Model step).
    5. Final radius = alpha * image contour + (1 - alpha) * model shape.

The GT is therefore used only to *learn* a population model (like any
statistical shape / atlas method); a prediction never reads the GT of the
image being segmented and does not depend on the file name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from segmentation import (BONES, Params as EdgeParams, PolarEdge, dp_closed_contour, fill_polygon,
                          polygon, preprocess)

DEFAULT_MODEL = Path(__file__).resolve().parent / 'models' / 'task1_shape_model.npz'


@dataclass
class ModelParams:
    n_angles: int = 72
    tmpl_half: tuple = (150, 170)          # whole-carpus template half width / height
    bone_half: int = 75                    # bone template half size
    scales: tuple = tuple(np.round(np.arange(0.80, 1.36, 0.05), 2))
    vote_radius: int = 10                  # max-filter radius for the part vote [px, scaled]
    w_global: float = 1.0
    w_bone: float = 1.0
    refine_win: int = 12                   # per-bone NCC refinement window [px, scaled]
    prior_width: float = 0.25              # DP shape prior width (relative)
    w_prior: float = 0.30
    w_outward: float = 0.0
    alpha: dict = field(default_factory=lambda: {'Capitate': 0.3, 'Scaphoid': 0.6, 'Lunate': 0.7})
    pca_modes: dict = field(default_factory=lambda: {'Capitate': 0, 'Scaphoid': 3, 'Lunate': 0})
    pca_ridge: float = 1.0
    pca_conf_floor: float = 0.2


def _norm(w: np.ndarray) -> np.ndarray:
    return ((w - w.mean()) / (w.std() + 1e-6)).astype(np.float32)


def _theta(k: int) -> np.ndarray:
    return np.linspace(0, 2 * np.pi, k, endpoint=False)


def radial_profile(mask: np.ndarray, centre, k: int, rmax: float = 160.0) -> np.ndarray:
    """Outer radius of a mask along k rays from centre (polar description of a shape)."""
    th = _theta(k)
    r = np.arange(0, rmax, 0.5, dtype=np.float32)
    X = (centre[0] + np.cos(th)[:, None] * r[None]).astype(np.float32)
    Y = (centre[1] + np.sin(th)[:, None] * r[None]).astype(np.float32)
    P = cv2.remap(mask.astype(np.float32), X, Y, cv2.INTER_LINEAR) > 0.5
    out = np.ones(k)
    for i in range(k):
        idx = np.nonzero(P[i])[0]
        if len(idx):
            out[i] = r[idx.max()]
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train(samples, mp: ModelParams | None = None, ep: EdgeParams | None = None) -> dict:
    """samples: iterable of (gray_image, {bone: bool mask}). Returns the model dict."""
    mp, ep = mp or ModelParams(), ep or EdgeParams()
    samples = list(samples)
    k = mp.n_angles
    HW, HH = mp.tmpl_half
    h = mp.bone_half
    areas = [sum(int(m[b].sum()) for b in BONES) for _, m in samples]
    mean_area = float(np.mean(areas))
    glob, bt, offs, radii = [], {b: [] for b in BONES}, {b: [] for b in BONES}, {b: [] for b in BONES}
    for (gray, masks), area in zip(samples, areas):
        _, sm = preprocess(gray, ep)
        s = np.sqrt(area / mean_area)
        cents = {}
        for b in BONES:
            ys, xs = np.nonzero(masks[b])
            cents[b] = np.array([xs.mean(), ys.mean()])
        t = np.mean([cents[b] for b in BONES], axis=0)
        A = np.array([[1 / s, 0, HW - t[0] / s], [0, 1 / s, HH - t[1] / s]])
        glob.append(_norm(cv2.warpAffine(sm, A, (2 * HW, 2 * HH), borderMode=cv2.BORDER_REFLECT)))
        for b in BONES:
            c = cents[b]
            A = np.array([[1 / s, 0, h - c[0] / s], [0, 1 / s, h - c[1] / s]])
            bt[b].append(_norm(cv2.warpAffine(sm, A, (2 * h, 2 * h), borderMode=cv2.BORDER_REFLECT)))
            offs[b].append((c - t) / s)
            radii[b].append(radial_profile(masks[b], c, k) / s)
    model = {'mean_area': np.float64(mean_area), 'tmpl': np.mean(glob, 0).astype(np.float32),
             'n_train': np.int64(len(samples))}
    for b in BONES:
        R = np.array(radii[b])
        mu = R.mean(0)
        _, sv, Vt = np.linalg.svd(R - mu, full_matrices=False)
        model[f'{b}_tmpl'] = np.mean(bt[b], 0).astype(np.float32)
        model[f'{b}_offset'] = np.mean(offs[b], 0)
        model[f'{b}_radius'] = mu
        model[f'{b}_pca'] = Vt.T
        model[f'{b}_pca_var'] = sv ** 2 / max(1, len(samples) - 1)
    return model


def save_model(model: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **model)


def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------
def _centre_map(img: np.ndarray, tm: np.ndarray, hw: int, hh: int) -> np.ndarray:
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


def locate(smooth: np.ndarray, model: dict, mp: ModelParams):
    """Multi-scale NCC + pictorial-structures vote. Returns (carpus centre, scale, bone centres, vote map)."""
    HW, HH = mp.tmpl_half
    h = mp.bone_half
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mp.vote_radius + 1,) * 2)
    best = (-np.inf, None)
    for s in mp.scales:
        img = cv2.resize(smooth, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
        if img.shape[0] < 2 * HH + 1 or img.shape[1] < 2 * HW + 1:
            continue
        vote = mp.w_global * _centre_map(img, model['tmpl'], HW, HH)
        maps = {}
        for b in BONES:
            cm = _centre_map(img, model[f'{b}_tmpl'], h, h)
            maps[b] = cm
            o = np.round(model[f'{b}_offset']).astype(int)
            vote = vote + mp.w_bone * _shift(cv2.dilate(cm, ker), int(o[0]), int(o[1]))
        y, x = np.unravel_index(int(np.argmax(vote)), vote.shape)
        if vote[y, x] > best[0]:
            best = (vote[y, x], (x, y, s, maps, vote))
    x, y, s, maps, vote = best[1]
    cents = {}
    W = mp.refine_win
    for b in BONES:
        o = np.round(model[f'{b}_offset']).astype(int)
        cx, cy = x + o[0], y + o[1]
        y0, x0 = max(0, cy - W), max(0, cx - W)
        sub = maps[b][y0:cy + W + 1, x0:cx + W + 1]
        if sub.size == 0:
            cents[b] = np.array([cx, cy], float) * s
            continue
        yy, xx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cents[b] = np.array([x0 + xx, y0 + yy], float) * s
    return np.array([x, y], float) * s, float(s), cents, vote


def _dp_with_prior(pe: PolarEdge, centre, rp: np.ndarray, mp: ModelParams) -> np.ndarray:
    r = pe.r[None]
    rp = np.maximum(rp, 5.0)[:, None]
    cost = -pe.edge(centre) + mp.w_prior * np.minimum(((r - rp) / (mp.prior_width * rp)) ** 2, 4.0) \
        - mp.w_outward * r / rp
    rad, _ = dp_closed_contour(cost[None].astype(np.float32), pe.p.max_step, pe.p.w_smooth)
    return rad[0].astype(float)


def segment_wrist_model(gray: np.ndarray, model: dict, mp: ModelParams | None = None,
                        ep: EdgeParams | None = None, return_debug: bool = False):
    mp = mp or ModelParams()
    ep = ep or EdgeParams(n_angles=mp.n_angles)
    enhanced, smooth = preprocess(gray, ep)
    pe = PolarEdge(smooth, ep)
    t, s, cents, vote = locate(smooth, model, mp)
    k = mp.n_angles
    masks, dbg = {}, {'enhanced': enhanced, 'smooth': smooth, 'global': (t, s), 'centres': cents,
                      'contours': {}, 'polar': {}, 'vote': vote, 'prior': {}}
    for b in BONES:
        c = cents[b]
        rp = model[f'{b}_radius'] * s
        rad = _dp_with_prior(pe, c, rp, mp)
        nm = mp.pca_modes.get(b, 0)
        if nm > 0:                                          # Active-Shape-Model style projection
            e = pe.edge(c)[np.arange(k), np.clip(rad.astype(int), 0, pe.p.max_radius - 1)]
            w = np.maximum(mp.pca_conf_floor, np.minimum(e, 1.0))
            ph = model[f'{b}_pca'][:, :nm] * s
            lam = model[f'{b}_pca_var'][:nm] * s * s
            A = ph.T @ (w[:, None] * ph) + mp.pca_ridge * np.diag(1 / lam) * w.mean()
            coef = np.linalg.solve(A, ph.T @ (w * (rad - rp)))
            rp = rp + ph @ coef
            rad = _dp_with_prior(pe, c, rp, mp)
        a = mp.alpha[b]
        rf = a * rad + (1 - a) * rp
        pts = polygon(c, pe.theta, rf)
        masks[b] = fill_polygon(pts, gray.shape[:2])
        if return_debug:
            dbg['contours'][b] = pts
            dbg['prior'][b] = polygon(c, pe.theta, rp)
            dbg['polar'][b] = (pe.unwrap(c), pe.edge(c), rad)
    return (masks, dbg) if return_debug else masks

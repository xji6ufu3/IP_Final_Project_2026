"""Build reference atlases from any subset of annotated images (research code, A-group).

`build_atlas(ids)` re-creates the procedure used offline for atlas/carpal_atlas.npz:
scale-normalise each annotated image by the size of its three bones, then average
  * the whole-carpus grey-level template and the three bone templates (CLAHE + Gaussian),
  * each bone-centre offset from the carpal centre,
  * each bone's radial shape r(theta).
With a single id it gives a *single-case* atlas (no averaging).
GT is read here only to build the atlas; segmentation never sees the GT of the test image
as long as the test id is not in `ids` (all experiments enforce this).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from carpal_atlas import AtlasParams  # noqa: E402
from core import get_xray  # noqa: E402
from segmentation import BONES, Params as EdgeParams, preprocess  # noqa: E402

DATA = ROOT / 'Public_20'
K = 72


def _norm(w):
    return ((w - w.mean()) / (w.std() + 1e-6)).astype(np.float32)


def radial_profile(mask, centre, k=K, rmax=160.0):
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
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


@lru_cache(maxsize=None)
def sample(i: int, prep: str = 'default'):
    """(smoothed image, {bone: mask}, total bone area) of annotated image i."""
    gray = get_xray(DATA / 'images' / f'{i}.png')
    sm = smooth_image(gray, prep)
    masks = {b: np.load(DATA / 'GT' / b / f'{i}.npy').astype(bool) for b in BONES}
    return sm, masks, float(sum(m.sum() for m in masks.values()))


PREPROCESSORS = {}


def smooth_image(gray, prep='default'):
    if prep == 'default':
        return preprocess(gray, EdgeParams())[1]
    return PREPROCESSORS[prep](gray)


def build_atlas(ids, prep='default', ref_area=None, ap: AtlasParams | None = None) -> dict:
    """Average atlas of the annotated images `ids` (a single id = single-case atlas).

    ref_area: area every case is normalised to (default: mean area of `ids`)."""
    ap = ap or AtlasParams()
    HW, HH = ap.tmpl_half
    h = ap.bone_half
    S = [sample(int(i), prep) for i in ids]
    ref = float(np.mean([a for *_, a in S])) if ref_area is None else ref_area
    glob, bt = [], {b: [] for b in BONES}
    offs, radii = {b: [] for b in BONES}, {b: [] for b in BONES}
    for sm, masks, area in S:
        s = np.sqrt(area / ref)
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
            radii[b].append(radial_profile(masks[b], c) / s)
    atlas = {'tmpl': np.mean(glob, 0).astype(np.float32)}
    for b in BONES:
        atlas[f'{b}_tmpl'] = np.mean(bt[b], 0).astype(np.float32)
        atlas[f'{b}_offset'] = np.mean(offs[b], 0)
        atlas[f'{b}_radius'] = np.mean(radii[b], 0)
    return atlas


def gt(b, i):
    return np.load(DATA / 'GT' / b / f'{i}.npy').astype(bool)

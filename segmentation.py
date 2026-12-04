"""Task 1 - Wrist X-ray carpal bone segmentation (Capitate / Scaphoid / Lunate).

Traditional image-processing pipeline only (no learning, no GT at inference):

  1. Intensity normalisation  : CLAHE (contrast-limited adaptive histogram equalisation)
  2. Noise / texture removal  : Gaussian low-pass filter
  3. Geometric transform      : Cartesian -> polar resampling around a candidate centre
                                (bilinear interpolation)
  4. Edge detection           : directional (radial) first derivative; a bone boundary
                                is a bright-inside -> dark-outside step
  5. Boundary extraction      : closed optimal contour by dynamic programming on the
                                polar edge map (a discrete active contour / "snake"),
                                with an elliptical shape-prior energy term
  6. Localisation             : exhaustive "matching" search of a 3-bone constellation
                                (translation + scale), then per-bone centre refinement
  7. Post-processing          : polygon filling + convex hull (morphology)

`segment_wrist(gray)` is the only entry point used for prediction. It receives the
X-ray image ONLY. Ground-truth masks are never read in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

BONES = ('Capitate', 'Scaphoid', 'Lunate')


@dataclass
class Params:
    # --- 1/2 pre-processing -------------------------------------------------
    clahe_clip: float = 2.0          # CLAHE clip limit
    clahe_tiles: int = 8             # CLAHE tile grid (8x8)
    gauss_sigma: float = 2.0         # Gaussian smoothing sigma [px]
    # --- 3/4 polar edge map --------------------------------------------------
    n_angles: int = 72               # rays (5 degrees apart)
    max_radius: int = 140            # ray length [px]
    deriv_step: int = 2              # central difference half-width [px]
    edge_norm: float = 8.0           # grey-level step that counts as edge strength 1
    edge_cap: float = 1.5            # saturate very strong edges (cortex of other bones)
    # --- 5 contour energy ----------------------------------------------------
    w_prior: float = 0.30            # weight of the elliptical shape prior
    prior_width: float = 0.25        # allowed relative deviation from the prior radius
    prior_cap: float = 4.0           # cap of the (normalised) quadratic prior penalty
    w_outward: float = 0.15          # small bias toward the OUTER edge (avoid inner edges)
    max_step: int = 2                # max radius change between adjacent rays [px]
    w_smooth: float = 0.05           # cost per px of radius change (contour smoothness)
    # --- 6 localisation --------------------------------------------------------
    search_dx: tuple = tuple(range(-48, 49, 12))
    search_dy: tuple = tuple(range(-60, 61, 12))
    search_scales: tuple = (0.9, 1.0, 1.1, 1.2)
    shift_sigma: float = 30.0        # soft limit for the global shift [px]
    w_shift: float = 0.10
    w_scale: float = 0.10
    refine_iters: int = 3
    refine_step: int = 8
    w_refine: float = 0.05
    # --- 7 post-processing -----------------------------------------------------
    convex_hull: bool = True
    # --- anatomical prior (650x650 PA wrist radiograph, image coordinates) ----
    # nominal centre (x, y) of each bone and an ellipse (semi-axis a, semi-axis b,
    # orientation in degrees, image y-axis pointing down). Chosen from anatomy and
    # tuned on Public_20 during development - they are 3+2 numbers per bone,
    # NOT masks.
    centres: dict = field(default_factory=lambda: {
        'Capitate': (328.6, 315.4),
        'Scaphoid': (260.4, 378.4),
        'Lunate': (350.4, 417.0),
    })
    ellipses: dict = field(default_factory=lambda: {
        'Capitate': (78.0, 50.0, 105.0),
        'Scaphoid': (66.0, 46.0, 42.0),
        'Lunate': (56.0, 41.0, 34.0),
    })


# ---------------------------------------------------------------------------
# 1-2. pre-processing
# ---------------------------------------------------------------------------
def preprocess(gray: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Return (CLAHE-enhanced uint8 image, Gaussian smoothed float32 image)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    clahe = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(p.clahe_tiles, p.clahe_tiles))
    enhanced = clahe.apply(gray)
    smooth = cv2.GaussianBlur(enhanced.astype(np.float32), (0, 0), p.gauss_sigma)
    return enhanced, smooth


# ---------------------------------------------------------------------------
# 3-4. polar resampling + radial edge map
# ---------------------------------------------------------------------------
class PolarEdge:
    def __init__(self, smooth: np.ndarray, p: Params):
        self.S = smooth
        self.p = p
        self.theta = np.linspace(0, 2 * np.pi, p.n_angles, endpoint=False)
        self.r = np.arange(p.max_radius, dtype=np.float32)
        self.cos = np.cos(self.theta)[:, None].astype(np.float32)
        self.sin = np.sin(self.theta)[:, None].astype(np.float32)

    def unwrap(self, centre) -> np.ndarray:
        """Polar image P[theta, r] = S(cx + r cos(theta), cy + r sin(theta))."""
        X = (centre[0] + self.cos * self.r[None]).astype(np.float32)
        Y = (centre[1] + self.sin * self.r[None]).astype(np.float32)
        return cv2.remap(self.S, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def edge(self, centre) -> np.ndarray:
        """Outward (bright -> dark) radial edge strength in [0, edge_cap]."""
        P = self.unwrap(centre)
        k = self.p.deriv_step
        d = np.zeros_like(P)
        d[:, k:-k] = (P[:, 2 * k:] - P[:, :-2 * k]) / (2 * k)    # dI/dr (central difference)
        return np.minimum(np.maximum(0.0, -d) / self.p.edge_norm, self.p.edge_cap)


def prior_radius(bone: str, theta: np.ndarray, scale: float, p: Params) -> np.ndarray:
    """Radius of the prior ellipse as a function of the ray angle."""
    a, b, ang = p.ellipses[bone]
    a, b = a * scale, b * scale
    t = theta - np.radians(ang)
    return a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2)


def contour_cost(pe: PolarEdge, bone: str, centre, scale: float) -> np.ndarray:
    """Energy E(theta, r) = -edge + shape-prior penalty - outward bias."""
    p = pe.p
    rp = prior_radius(bone, pe.theta, scale, p)[:, None]
    r = pe.r[None]
    prior = np.minimum(((r - rp) / (p.prior_width * rp)) ** 2, p.prior_cap)
    return -pe.edge(centre) + p.w_prior * prior - p.w_outward * r / rp


# ---------------------------------------------------------------------------
# 5. closed optimal contour by dynamic programming (batched)
# ---------------------------------------------------------------------------
def dp_closed_contour(cost: np.ndarray, max_step: int, w_smooth: float):
    """Minimum-energy closed path r(theta) through cost[N, K, R].

    Constraint |r_k - r_(k-1)| <= max_step, extra cost w_smooth*|dr|.
    Closedness is obtained by unrolling the angle axis three times and keeping
    the middle lap (the path has 'forgotten' its arbitrary start by then).
    Returns radii[N, K] and the mean (negated) energy along the contour.
    """
    N, K, R = cost.shape
    C = np.concatenate([cost, cost, cost], axis=1)
    acc = C[:, 0].copy()
    back = np.zeros((N, 3 * K, R), np.int16)
    idx = np.arange(R)
    for k in range(1, 3 * K):
        best = np.full((N, R), np.inf, np.float32)
        arg = np.zeros((N, R), np.int16)
        for d in range(-max_step, max_step + 1):
            if d > 0:
                sh = np.full((N, R), np.inf, np.float32); sh[:, d:] = acc[:, :R - d]
            elif d < 0:
                sh = np.full((N, R), np.inf, np.float32); sh[:, :d] = acc[:, -d:]
            else:
                sh = acc
            v = sh + w_smooth * abs(d)
            m = v < best
            best[m] = v[m]
            arg[m] = np.broadcast_to(idx - d, (N, R))[m]
        acc = best + C[:, k]
        back[:, k] = arg
    path = np.zeros((N, 3 * K), np.int64)
    path[:, -1] = np.argmin(acc, axis=1)
    n = np.arange(N)
    for k in range(3 * K - 1, 0, -1):
        path[:, k - 1] = back[n, k, path[:, k]]
    radii = path[:, K:2 * K]
    score = -np.take_along_axis(cost, radii[:, :, None], axis=2)[:, :, 0].mean(axis=1)
    return radii, score


def fit_contours(pe: PolarEdge, bone: str, centres, scales):
    cost = np.stack([contour_cost(pe, bone, c, s) for c, s in zip(centres, scales)])
    return dp_closed_contour(cost.astype(np.float32), pe.p.max_step, pe.p.w_smooth)


def polygon(centre, theta, radii) -> np.ndarray:
    pts = np.stack([centre[0] + np.cos(theta) * radii, centre[1] + np.sin(theta) * radii], axis=1)
    return np.round(pts).astype(np.int32)


def fill_polygon(pts: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m


# ---------------------------------------------------------------------------
# 6. localisation
# ---------------------------------------------------------------------------
def global_search(pe: PolarEdge, p: Params):
    """Translate/scale the 3-bone constellation and keep the best total contour energy."""
    cand = [(dx, dy, s) for dx in p.search_dx for dy in p.search_dy for s in p.search_scales]
    total = np.zeros(len(cand))
    for bone in BONES:
        cx, cy = p.centres[bone]
        _, sc = fit_contours(pe, bone, [(cx + dx, cy + dy) for dx, dy, _ in cand], [s for *_, s in cand])
        total += sc
    penalty = np.array([p.w_shift * (dx * dx + dy * dy) / p.shift_sigma ** 2 + p.w_scale * np.log(s) ** 2 / 0.01
                        for dx, dy, s in cand])
    j = int(np.argmax(total - penalty))
    return cand[j]


def segment_bone(pe: PolarEdge, bone: str, start, scale, p: Params, shape):
    c = np.asarray(start, float)
    offs = [(ex, ey) for ex in (-p.refine_step, 0, p.refine_step) for ey in (-p.refine_step, 0, p.refine_step)]
    reg = p.w_refine * np.array([(ex * ex + ey * ey) / p.refine_step ** 2 for ex, ey in offs])
    for _ in range(p.refine_iters):
        loc = [(c[0] + ex, c[1] + ey) for ex, ey in offs]
        radii, sc = fit_contours(pe, bone, loc, [scale] * len(loc))
        j = int(np.argmax(sc - reg))
        m = fill_polygon(polygon(loc[j], pe.theta, radii[j]), shape)
        ys, xs = np.nonzero(m)
        c = np.array([xs.mean(), ys.mean()])          # move the pole to the region centroid
    radii, _ = fit_contours(pe, bone, [c], [scale])
    pts = polygon(c, pe.theta, radii[0])
    return pts, c


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def segment_wrist(gray: np.ndarray, p: Params | None = None, return_debug: bool = False):
    """Segment the three carpal bones. Returns {bone: uint8 mask (0/1)}."""
    p = p or Params()
    enhanced, smooth = preprocess(gray, p)
    pe = PolarEdge(smooth, p)
    dx, dy, scale = global_search(pe, p)
    masks, debug = {}, {'enhanced': enhanced, 'smooth': smooth, 'global': (dx, dy, scale),
                        'contours': {}, 'centres': {}, 'polar': {}}
    for bone in BONES:
        cx, cy = p.centres[bone]
        pts, c = segment_bone(pe, bone, (cx + dx, cy + dy), scale, p, gray.shape[:2])
        m = fill_polygon(pts, gray.shape[:2])
        if p.convex_hull:
            hull = cv2.convexHull(pts)
            m = fill_polygon(hull.reshape(-1, 2), gray.shape[:2])
        masks[bone] = m
        if return_debug:
            debug['contours'][bone] = pts
            debug['centres'][bone] = c
            debug['polar'][bone] = (pe.unwrap(c), pe.edge(c), contour_cost(pe, bone, c, scale))
    return (masks, debug) if return_debug else masks

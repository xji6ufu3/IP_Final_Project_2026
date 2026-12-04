"""A-group: where does the atlas come from? (single-case, few-shot, multi-atlas)

  a0   averaged atlas, leave-one-out                       (baseline 0.9288)
  a1   single-case atlas: atlas from image k only, tested on the other 19 -> 20x20 matrix
  a2   few-shot curve: average atlas of N random images (N = 1,2,3,5,10,19), 10 draws
  a3   multi-atlas (no averaging): atlas selection / majority-vote label fusion over the
       19 single-case atlases of the other images (re-uses the a1 matrix)

A test image is never part of the atlas it is segmented with. Scale search is widened to
0.70-1.45 because a single case can be smaller/larger than the average.

Usage: python experiments/atlas_experiments.py a0|a1|a2|a3
"""
from __future__ import annotations

import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_tools as T  # noqa: E402
from carpal_atlas import AtlasParams, segment_wrist_atlas  # noqa: E402
from core import dice_score, get_xray  # noqa: E402
from segmentation import BONES, fill_polygon  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
CACHE = Path(__file__).resolve().parent / 'cache'
WIDE = AtlasParams(scales=tuple(np.round(np.arange(0.70, 1.46, 0.05), 2)))


def run_one(args):
    """Segment image i with the atlas built from `ids`; return dice, score, contours."""
    i, ids, prep, ap = args
    assert i not in ids
    atlas = T.build_atlas(ids, prep)
    gray = get_xray(T.DATA / 'images' / f'{i}.png')
    masks, dbg = segment_wrist_atlas(gray, atlas, ap, return_debug=True)
    d = [dice_score(masks[b].astype(bool), T.gt(b, i)) for b in BONES]
    return dict(i=i, ids=list(ids), dice=d, score=float(dbg['vote'].max()),
                contours={b: dbg['contours'][b].astype(np.float32) for b in BONES})


def pool_run(jobs):
    with Pool(4) as p:
        return p.map(run_one, jobs, chunksize=2)


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    path = OUT / 'atlas_experiments.json'
    allres = json.load(open(path)) if path.is_file() else {}
    allres[name] = obj
    json.dump(allres, open(path, 'w'), indent=1)


def a0():
    for tag, ap in (('default_scales', AtlasParams()), ('wide_scales', WIDE)):
        R = pool_run([(i, tuple(j for j in range(20) if j != i), 'default', ap) for i in range(20)])
        D = np.array([r['dice'] for r in R])
        print(f'A0 mean-atlas LOO ({tag}): {D.mean():.4f} {D.mean(0).round(4)} min {D.mean(1).min():.3f}', flush=True)
        save(f'A0_mean_atlas_LOO_{tag}', dict(mean=float(D.mean()), per_bone=D.mean(0).round(4).tolist(),
                                              per_image=D.mean(1).round(4).tolist()))


def a1():
    f = CACHE / 'a1_single_atlas.pkl'
    if f.is_file():
        R = pickle.load(open(f, 'rb'))
    else:
        R = pool_run([(i, (k,), 'default', WIDE) for k in range(20) for i in range(20) if i != k])
        CACHE.mkdir(exist_ok=True)
        pickle.dump(R, open(f, 'wb'))
    M = np.full((20, 20, 3), np.nan)            # M[k, i] = Dice of image i with atlas k
    S = np.full((20, 20), np.nan)
    for r in R:
        M[r['ids'][0], r['i']] = r['dice']
        S[r['ids'][0], r['i']] = r['score']
    per_k = np.nanmean(M.mean(2), 1)
    order = np.argsort(-per_k)
    print('A1 single-case atlas, mean Dice on the other 19 images per prototype k:')
    for k in order:
        print(f'  k={k:2d}  {per_k[k]:.4f}  per-bone {np.nanmean(M[k], 0).round(4)}  worst {np.nanmin(M[k].mean(1)):.3f}')
    print(f'  expected (random k): {per_k.mean():.4f}   best {per_k.max():.4f}   median {np.median(per_k):.4f}   worst {per_k.min():.4f}')
    # (b) GT-free medoid: the case whose whole-carpus template correlates best with the others
    tm = np.stack([T.build_atlas((k,))['tmpl'].ravel() for k in range(20)])
    C = np.corrcoef(tm)
    np.fill_diagonal(C, np.nan)
    medoid = int(np.nanargmax(np.nanmean(C, 1)))
    # (c) 4-fold CV selection of k by Dice
    cv = np.zeros((20, 3))
    for f in range(4):
        te = np.arange(20)[f::4]
        tr = np.setdiff1d(np.arange(20), te)
        cand = [k for k in range(20) if k not in te]                # prototype must not be a test image
        k_best = max(cand, key=lambda k: np.nanmean(M[k][[i for i in tr if i != k]].mean(1)))
        cv[te] = M[k_best, te]
    print(f'  medoid k={medoid}: {per_k[medoid]:.4f}    4-fold CV choice: {cv.mean():.4f} {cv.mean(0).round(4)}')
    save('A1_single_case_atlas', dict(per_prototype=per_k.round(4).tolist(), expected=float(per_k.mean()),
                                      best=float(per_k.max()), best_k=int(order[0]), median=float(np.median(per_k)),
                                      worst=float(per_k.min()), worst_k=int(order[-1]), medoid_k=medoid,
                                      medoid=float(per_k[medoid]), cv_choice=float(cv.mean()),
                                      cv_choice_per_bone=cv.mean(0).round(4).tolist(),
                                      matrix_mean=np.nan_to_num(M.mean(2), nan=-1).round(4).tolist()))


def a2():
    rng = np.random.default_rng(0)
    res = {}
    for N in (2, 3, 5, 10):
        jobs = []
        for rep in range(10):
            ids = tuple(sorted(rng.choice(20, N, replace=False).tolist()))
            jobs += [(i, ids, 'default', WIDE) for i in range(20) if i not in ids]
        R = pool_run(jobs)
        reps = {}
        for r in R:
            reps.setdefault(tuple(r['ids']), []).append(np.mean(r['dice']))
        m = [np.mean(v) for v in reps.values()]
        res[N] = dict(mean=float(np.mean(m)), std=float(np.std(m)), min=float(np.min(m)), max=float(np.max(m)))
        print(f'A2 N={N:2d}: mean {np.mean(m):.4f} +- {np.std(m):.4f} (range {np.min(m):.4f}-{np.max(m):.4f})', flush=True)
    save('A2_few_shot', res)


def a3():
    R = pickle.load(open(CACHE / 'a1_single_atlas.pkl', 'rb'))
    by_i = {}
    for r in R:
        by_i.setdefault(r['i'], []).append(r)
    out = {}
    for top in (1, 3, 5, 7, 9, 19):
        D = []
        for i in range(20):
            rs = sorted(by_i[i], key=lambda r: -r['score'])[:top]
            row = []
            for b in BONES:
                acc = np.zeros((650, 650), np.float32)
                for r in rs:
                    acc += fill_polygon(r['contours'][b].astype(np.int32), (650, 650))
                row.append(dice_score(acc > len(rs) / 2, T.gt(b, i)))
            D.append(row)
        D = np.array(D)
        name = 'atlas selection (best NCC vote)' if top == 1 else f'majority vote of top-{top} atlases'
        print(f'A3 {name:38s}: {D.mean():.4f} {D.mean(0).round(4)} min {D.mean(1).min():.3f}', flush=True)
        out[f'top{top}'] = dict(mean=float(D.mean()), per_bone=D.mean(0).round(4).tolist(),
                                per_image=D.mean(1).round(4).tolist())
    save('A3_multi_atlas', out)


# ---------------------------------------------------------------- A4: SIFT registration (Ch11)
_SIFT = {}


def _sift(i):
    if i not in _SIFT:
        import cv2
        g = cv2.createCLAHE(2.0, (8, 8)).apply(get_xray(T.DATA / 'images' / f'{i}.png'))
        _SIFT[i] = cv2.SIFT_create(nfeatures=4000).detectAndCompute(g, None)
    return _SIFT[i]


def run_sift(args):
    """Register single reference case k to image i with SIFT + RANSAC (similarity), map the
    reference shapes, then DP contour with the mapped shape as prior (same as the atlas path)."""
    import cv2
    from carpal_atlas import _dp_with_prior
    from segmentation import Params as EdgeParams, PolarEdge, polygon, preprocess
    i, k = args
    kp1, d1 = _sift(k)
    kp2, d2 = _sift(i)
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [a for a, b in m if a.distance < 0.8 * b.distance]
    src = np.float32([kp1[a.queryIdx].pt for a in good])
    dst = np.float32([kp2[a.trainIdx].pt for a in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=5000)
    ap = AtlasParams()
    ep = EdgeParams()
    pe = PolarEdge(preprocess(get_xray(T.DATA / 'images' / f'{i}.png'), ep)[1], ep)
    d = []
    for b in BONES:
        g = T.gt(b, k).astype(np.uint8)
        if M is None:
            d.append(0.0); continue
        w = cv2.warpAffine(g, M, (650, 650), flags=cv2.INTER_NEAREST)
        if w.sum() < 50:
            d.append(0.0); continue
        ys, xs = np.nonzero(w)
        c = np.array([xs.mean(), ys.mean()])
        rp = T.radial_profile(w, c)
        rad = _dp_with_prior(pe, c, rp, ap)
        a = ap.alpha[b]
        pts = polygon(c, pe.theta, a * rad + (1 - a) * rp)
        d.append(dice_score(fill_polygon(pts, (650, 650)).astype(bool), T.gt(b, i)))
    return k, i, d, int(inl.sum()) if inl is not None else 0


def a4():
    with Pool(4) as p:
        R = p.map(run_sift, [(i, k) for k in range(20) for i in range(20) if i != k], chunksize=19)
    M = np.full((20, 20, 3), np.nan)
    NI = np.zeros((20, 20))
    for k, i, d, n in R:
        M[k, i] = d
        NI[k, i] = n
    per_k = np.nanmean(M.mean(2), 1)
    print('A4 SIFT+RANSAC single-case registration, mean Dice on the other 19 per reference k:')
    print('  ' + '  '.join(f'k{k}:{v:.3f}' for k, v in enumerate(per_k)))
    print(f'  expected (random k): {per_k.mean():.4f}  best {per_k.max():.4f} (k={int(per_k.argmax())})  '
          f'median {np.median(per_k):.4f}  worst {per_k.min():.4f}')
    # multi-reference: per test image keep the reference with most RANSAC inliers (no GT needed)
    sel = np.array([M[int(np.nanargmax(np.where(np.arange(20) == i, -1, NI[:, i]))), i] for i in range(20)])
    print(f'  best-inlier reference per image: {sel.mean():.4f} {sel.mean(0).round(4)} min {sel.mean(1).min():.3f}')
    save('A4_sift_registration', dict(per_reference=per_k.round(4).tolist(), expected=float(per_k.mean()),
                                      best=float(per_k.max()), median=float(np.median(per_k)),
                                      worst=float(per_k.min()), inlier_selection=float(sel.mean()),
                                      inlier_selection_per_bone=sel.mean(0).round(4).tolist()))


if __name__ == '__main__':
    {'a0': a0, 'a1': a1, 'a2': a2, 'a3': a3, 'a4': a4}[sys.argv[1]]()

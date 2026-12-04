"""C-group: combine the winners of the A/B groups.

  c1  GrabCut (graph cut, Ch10) band/iteration sweep on the LOO atlas masks, chosen by 4-fold CV
  c2  multi-atlas majority vote (top-k single-case atlases, A3) + GrabCut
  c3  GrabCut on template-free results (bilateral + E5 pictorial, CV weights) and on classic
  c4  single-case atlas (prototype chosen by 4-fold CV, A1) + GrabCut

Usage: python experiments/combo_experiments.py c1|c2|c3|c4
"""
from __future__ import annotations

import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas_tools as T  # noqa: E402
import textbook_ops as O  # noqa: E402
from core import dice_score, get_xray  # noqa: E402
from segmentation import BONES, fill_polygon  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
CACHE = Path(__file__).resolve().parent / 'cache'
SHAPE = (650, 650)
GRID = [(band, it) for band in (5, 10, 15, 20) for it in (3, 5)]


def grabcut(gray, m, band=10, iters=3):
    """Graph-cut refinement: sure FG = mask eroded by `band`, sure BG = outside mask dilated by
    `band`, the band in between is 'probable' and is decided by GrabCut (GMM + min-cut)."""
    e8 = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    gm = np.full(SHAPE, cv2.GC_BGD, np.uint8)
    gm[cv2.dilate(m, O.disk(band)) > 0] = cv2.GC_PR_BGD
    gm[m > 0] = cv2.GC_PR_FGD
    gm[cv2.erode(m, O.disk(band)) > 0] = cv2.GC_FGD
    try:
        cv2.grabCut(cv2.cvtColor(e8, cv2.COLOR_GRAY2BGR), gm, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m
    out = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(out)
    return (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) if n > 1 else out


def sweep(args):
    """Dice[len(GRID)+1, 3] of one image for its masks: row 0 = no refinement."""
    i, masks = args
    gray = get_xray(T.DATA / 'images' / f'{i}.png')
    rows = [[dice_score(masks[b].astype(bool), T.gt(b, i)) for b in BONES]]
    for band, it in GRID:
        rows.append([dice_score(grabcut(gray, masks[b], band, it).astype(bool), T.gt(b, i)) for b in BONES])
    return rows


def cv_pick(D):
    """D[20, n_cfg, 3]; config chosen on 15 images, tested on 5 (4 folds)."""
    idx = np.arange(20)
    out = np.zeros((20, 3)); chosen = []
    for f in range(4):
        te = idx[f::4]; tr = np.setdiff1d(idx, te)
        k = int(np.argmax(D[tr].mean(axis=(0, 2))))
        out[te] = D[te, k]; chosen.append(k)
    return out, chosen


def evaluate(name, mask_sets):
    with Pool(4) as p:
        D = np.array(p.map(sweep, list(enumerate(mask_sets))))
    cv, chosen = cv_pick(D[:, 1:])
    names = [f'band{b}_it{it}' for b, it in GRID]
    print(f'{name:40s} before {D[:, 0].mean():.4f} | GrabCut CV {cv.mean():.4f} {cv.mean(0).round(4)} '
          f'min {cv.mean(1).min():.3f} | folds {[names[c] for c in chosen]}', flush=True)
    for j, nm in enumerate(names):
        print(f'      {nm:14s} {D[:, j + 1].mean():.4f}')
    res = dict(before=float(D[:, 0].mean()), before_per_bone=D[:, 0].mean(0).round(4).tolist(),
               cv_mean=float(cv.mean()), cv_per_bone=cv.mean(0).round(4).tolist(),
               cv_min_image=float(cv.mean(1).min()), cv_per_image=cv.mean(1).round(4).tolist(),
               fold_configs=[names[c] for c in chosen],
               per_config={nm: float(D[:, j + 1].mean()) for j, nm in enumerate(names)})
    path = OUT / 'combo_experiments.json'
    allres = json.load(open(path)) if path.is_file() else {}
    allres[name] = res
    json.dump(allres, open(path, 'w'), indent=1)
    return D


def loo_masks():
    import textbook_experiments as X
    f = CACHE / 'loo_atlas_masks.pkl'
    if f.is_file():
        return pickle.load(open(f, 'rb'))
    with Pool(4) as p:
        R = p.map(X.segment, range(20))
    M = [{b: fill_polygon(c[b], SHAPE) for b in BONES} for c, _ in R]
    pickle.dump(M, open(f, 'wb'))
    return M


def fused(top):
    R = pickle.load(open(CACHE / 'a1_single_atlas.pkl', 'rb'))
    by_i = {}
    for r in R:
        by_i.setdefault(r['i'], []).append(r)
    out = []
    for i in range(20):
        rs = sorted(by_i[i], key=lambda r: -r['score'])[:top]
        m = {}
        for b in BONES:
            acc = np.zeros(SHAPE, np.float32)
            for r in rs:
                acc += fill_polygon(r['contours'][b].astype(np.int32), SHAPE)
            m[b] = (acc > len(rs) / 2).astype(np.uint8)
        out.append(m)
    return out


def c1():
    evaluate('C1 LOO mean atlas + GrabCut', loo_masks())


def c2():
    for top in (5, 9):
        evaluate(f'C2 multi-atlas top-{top} vote + GrabCut', fused(top))


def c3():
    import common as C
    import select_experiments as SE
    res = C.build_cache('bilateral')
    summ = json.load(open(OUT / 'selection_experiments.json'))['bilateral/E5_pictorial']
    sets = []
    for i in range(20):
        w = summ['fold_configs'][i % 4]
        dC = res[i]['Capitate']; cC = SE.centres(dC); sC = dC['cand'][:, 2]
        tot = SE.unary(dC, w) - w['a'] * ((cC - SE.NOM['Capitate']) ** 2).sum(1) / 900
        arg = {}
        for b in ('Scaphoid', 'Lunate'):
            cb = SE.centres(res[i][b]); sb = res[i][b]['cand'][:, 2]
            off = SE.NOM[b] - SE.NOM['Capitate']
            geo = ((cb[None, :, 0] - (cC[:, :1] + off[0] * sC[:, None])) ** 2 +
                   (cb[None, :, 1] - (cC[:, 1:] + off[1] * sC[:, None])) ** 2) / 400.0
            M = SE.unary(res[i][b], w)[None] - w['r'] * geo - w['s'] * np.log(sb[None] / sC[:, None]) ** 2 / 0.0225
            arg[b] = M.argmax(1); tot = tot + M.max(1)
        jc = int(np.argmax(tot))
        pick = {'Capitate': jc, 'Scaphoid': int(arg['Scaphoid'][jc]), 'Lunate': int(arg['Lunate'][jc])}
        sets.append({b: C.mask_of(res[i][b], pick[b]).astype(np.uint8) for b in BONES})
    evaluate('C3 template-free (bilateral E5) + GrabCut', sets)
    classic = [{b: np.load(T.ROOT / 'Student_Output_Classic' / b / f'{i}.npy').astype(np.uint8) for b in BONES}
               for i in range(20)]
    evaluate('C3 classic + GrabCut', classic)


def c4():
    R = pickle.load(open(CACHE / 'a1_single_atlas.pkl', 'rb'))
    j = json.load(open(OUT / 'atlas_experiments.json'))['A1_single_case_atlas']
    M = np.array(j['matrix_mean'])           # M[k, i], -1 on the diagonal
    sets = [None] * 20
    idx = np.arange(20)
    for f in range(4):
        te = idx[f::4]; tr = np.setdiff1d(idx, te)
        cand = [k for k in range(20) if k not in te]
        k_best = max(cand, key=lambda k: np.mean([M[k, i] for i in tr if i != k]))
        for i in te:
            r = next(r for r in R if r['ids'][0] == k_best and r['i'] == i)
            sets[i] = {b: fill_polygon(r['contours'][b].astype(np.int32), SHAPE) for b in BONES}
    evaluate('C4 single-case atlas (CV-chosen) + GrabCut', sets)


if __name__ == '__main__':
    {'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4}[sys.argv[1]]()

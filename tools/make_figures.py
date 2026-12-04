"""Generate the figures used in PROJECT_GUIDE.md (report / demo material).

GT is read here ONLY for visual comparison and statistics; the segmentation
itself (carpal_atlas / segmentation) never sees the GT of the image it segments.

Usage (after `python run_task1.py`):
    python tools/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import dice_score, get_xray  # noqa: E402
from segmentation import BONES  # noqa: E402
from carpal_atlas import load_atlas, segment_wrist_atlas  # noqa: E402

for f in ('WenQuanYi Zen Hei', 'Noto Sans CJK TC', 'Microsoft JhengHei', 'PingFang TC'):
    plt.rcParams['font.sans-serif'] = [f] + plt.rcParams['font.sans-serif']
plt.rcParams['axes.unicode_minus'] = False

DATA = ROOT / 'Public_20'
PRED = ROOT / 'Student_Output'
OUT = ROOT / 'docs' / 'figures'
COL = {'Capitate': (0.92, 0.21, 0.25), 'Scaphoid': (0.10, 0.70, 0.35), 'Lunate': (0.17, 0.42, 0.85)}
COL_BGR = {b: tuple(int(255 * v) for v in c[::-1]) for b, c in COL.items()}


def gt(bone, i):
    return np.load(DATA / 'GT' / bone / f'{i}.npy').astype(bool)


def pred(bone, i):
    return np.load(PRED / bone / f'{i}.npy').astype(bool)


def draw(gray, masks, colors, thick=2):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for m, c in zip(masks, colors):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, c, thick, cv2.LINE_AA)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def fig_gt_and_profile(i=0):
    g = get_xray(DATA / 'images' / f'{i}.png')
    G = {b: gt(b, i) for b in BONES}
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    ax[0].imshow(g, cmap='gray'); ax[0].set_title(f'{i}.png 原始影像 (650×650)')
    ov = draw(g, [G[b] for b in BONES], [COL_BGR[b] for b in BONES])
    ax[1].imshow(ov[180:520, 150:490]); ax[1].set_title('GT 輪廓（放大）：紅 Capitate / 綠 Scaphoid / 藍 Lunate')
    ys, xs = np.nonzero(G['Capitate']); cx = int(xs.mean())
    ys2, xs2 = np.nonzero(G['Lunate']); lx = int(xs2.mean())
    x_line = (cx + lx) // 2
    ax[1].axvline(x_line - 150, color='yellow', lw=1, ls='--')
    sm = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2)
    prof = sm[:, x_line]
    y = np.arange(650)
    ax[2].plot(y[180:520], prof[180:520], 'k', lw=1.2)
    for b in BONES:
        col = G[b][:, x_line]
        if col.any():
            yy = np.nonzero(col)[0]
            ax[2].axvspan(yy.min(), yy.max(), color=COL[b], alpha=0.18, label=f'GT {b}')
    ax[2].set_xlabel('y (row)'); ax[2].set_ylabel('灰階 (Gaussian σ=2)')
    ax[2].set_title(f'沿 x={x_line} 的垂直灰階剖面（黃虛線）')
    ax[2].legend(loc='lower left')
    for a in ax[:2]:
        a.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'fig1_gt_profile_img0.png', dpi=110); plt.close(fig)


def fig_pipeline(i=0):
    g = get_xray(DATA / 'images' / f'{i}.png')
    masks, dbg = segment_wrist_atlas(g, load_atlas(), return_debug=True)
    sm = np.clip(dbg['smooth'], 0, 255).astype(np.uint8)
    gx = cv2.Sobel(dbg['smooth'], cv2.CV_32F, 1, 0); gy = cv2.Sobel(dbg['smooth'], cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy); grad = np.clip(grad / np.percentile(grad, 99), 0, 1)
    canny = cv2.Canny(sm, 20, 50)
    _, E, rad = dbg['polar']['Capitate']
    vote = dbg['vote']
    loc = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for b in BONES:
        cv2.polylines(loc, [dbg['prior'][b].reshape(-1, 1, 2)], True, COL_BGR[b], 2, cv2.LINE_AA)
        c = dbg['centres'][b]
        cv2.drawMarker(loc, (int(c[0]), int(c[1])), COL_BGR[b], cv2.MARKER_CROSS, 18, 2)
    loc = cv2.cvtColor(loc, cv2.COLOR_BGR2RGB)
    ov = draw(g, [masks[b] for b in BONES], [COL_BGR[b] for b in BONES])
    gtv = draw(g, [gt(b, i) for b in BONES] + [masks[b] for b in BONES],
               [(0, 200, 0)] * 3 + [(0, 0, 255)] * 3, 1)
    crop = (slice(180, 520), slice(150, 490))
    panels = [
        (g[crop], 'gray', '① 原始影像'),
        (dbg['enhanced'][crop], 'gray', '② CLAHE (clip=2, 8×8)'),
        (grad[crop], 'magma', '③ Gaussian σ=2 後的 Sobel 梯度'),
        (canny[crop], 'gray', '④ Canny 邊緣 (20/50)，供觀察'),
        (np.clip(vote, 0, None), 'viridis', f'⑤ 多尺度 NCC 投票圖（最佳尺度 {dbg["global"][1]:.2f}）'),
        (loc[crop], None, '⑥ 定位結果：中心 + 參考形狀'),
        (E, 'magma', '⑦'),
        (ov[crop], None, '⑧ 最終分割'),
        (gtv[crop], None, '⑨ 綠 GT / 紅 預測'),
    ]
    fig, ax = plt.subplots(3, 3, figsize=(14, 14))
    for a, (img, cmap, t) in zip(ax.ravel(), panels):
        a.imshow(img, cmap=cmap, aspect='auto' if img.shape[0] != img.shape[1] else 'equal')
        a.set_title(t, fontsize=12); a.axis('off')
    ax[2, 0].plot(rad, np.arange(len(rad)), 'c.', ms=4)
    ax[2, 0].set_title('⑦ Capitate 極座標徑向邊緣 + DP 路徑 (青色)', fontsize=12)
    d = {b: dice_score(masks[b].astype(bool), gt(b, i)) for b in BONES}
    fig.suptitle(f'{i}.png 處理流程（Atlas 模板比對 + DP 主動輪廓）  |  Dice  C={d["Capitate"]:.3f}  S={d["Scaphoid"]:.3f}  L={d["Lunate"]:.3f}', fontsize=15)
    fig.tight_layout(); fig.savefig(OUT / 'fig2_pipeline_img0.png', dpi=100); plt.close(fig)


def fig_compare():
    def load(folder):
        return np.array([[dice_score(np.load(ROOT / folder / b / f'{i}.npy').astype(bool), gt(b, i))
                          for b in BONES] for i in range(20)])
    sets = [('Classic（橢圓先驗）', 'Student_Output_Classic'), ('Atlas（LOO 驗證）', 'Student_Output_LOO'),
            ('Atlas（最終版）', 'Student_Output')]
    vals = [(n, load(f)) for n, f in sets if (ROOT / f).is_dir()]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={'width_ratios': [1, 2]})
    w = 0.27
    for k, (n, D) in enumerate(vals):
        m = list(D.mean(0)) + [D.mean()]
        ax[0].bar(np.arange(4) + (k - 1) * w, m, w, label=n)
        for x, v in zip(np.arange(4) + (k - 1) * w, m):
            ax[0].text(x, v + 0.003, f'{v:.3f}', ha='center', fontsize=8)
        ax[1].plot(range(20), D.mean(1), 'o-', label=n)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(list(BONES) + ['Mean']); ax[0].set_ylim(0.8, 1.0)
    ax[0].set_title('各骨平均 Dice'); ax[0].legend(fontsize=8, loc='lower right')
    ax[1].set_xticks(range(20)); ax[1].set_xlabel('image id'); ax[1].set_ylabel('三骨平均 Dice'); ax[1].set_ylim(0.6, 1.0)
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=9); ax[1].set_title('各影像三骨平均 Dice')
    fig.tight_layout(); fig.savefig(OUT / 'fig5_method_compare.png', dpi=100); plt.close(fig)


def fig_montage():
    fig, ax = plt.subplots(4, 5, figsize=(20, 16.5))
    for i, a in enumerate(ax.ravel()):
        g = get_xray(DATA / 'images' / f'{i}.png')
        P = [pred(b, i) for b in BONES]; G = [gt(b, i) for b in BONES]
        img = draw(g, G, [(0, 200, 0)] * 3, 1)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        for m, b in zip(P, BONES):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, COL_BGR[b], 2, cv2.LINE_AA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        d = [dice_score(p_, g_) for p_, g_ in zip(P, G)]
        a.imshow(img[170:530, 140:500]); a.axis('off')
        a.set_title(f'{i}.png  C {d[0]:.2f} | S {d[1]:.2f} | L {d[2]:.2f}', fontsize=12)
    fig.suptitle('Public_20 全部結果（綠細線 = GT；粗線 = 預測：紅 Capitate / 綠 Scaphoid / 藍 Lunate）', fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / 'fig3_results_montage.png', dpi=80); plt.close(fig)


def fig_dice():
    D = np.array([[dice_score(pred(b, i), gt(b, i)) for b in BONES] for i in range(20)])
    fig, ax = plt.subplots(figsize=(14, 4.8))
    w = 0.27
    for k, b in enumerate(BONES):
        ax.bar(np.arange(20) + (k - 1) * w, D[:, k], w, color=COL[b], label=f'{b} (mean {D[:, k].mean():.3f})')
    ax.axhline(D.mean(), color='k', ls='--', lw=1, label=f'Overall mean {D.mean():.3f}')
    ax.set_xticks(range(20)); ax.set_xlabel('image id'); ax.set_ylabel('Dice'); ax.set_ylim(0.4, 1.0)
    ax.legend(ncol=4, loc='lower center'); ax.grid(axis='y', alpha=0.3)
    ax.set_title('Public_20 各影像 Dice Coefficient')
    fig.tight_layout(); fig.savefig(OUT / 'fig4_dice_bar.png', dpi=100); plt.close(fig)
    return D


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    fig_gt_and_profile(0)
    fig_pipeline(0)
    fig_montage()
    D = fig_dice()
    fig_compare()
    print('mean dice per bone', D.mean(0).round(4), 'overall', D.mean().round(4))

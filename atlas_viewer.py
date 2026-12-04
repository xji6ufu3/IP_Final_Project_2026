"""Atlas & Mask Viewer - visualise the reference atlas, X-rays with masks, and any .npy/.npz file.

    python atlas_viewer.py
    python atlas_viewer.py --xrays Public_20/images --gt Public_20/GT --pred Student_Output --pred2 Student_Output_Classic

Tabs
  1. Atlas         : whole-carpus template, three bone templates, reference shapes r(theta),
                     bone offsets and a polar plot of the reference radii
  2. X-ray & Masks : X-ray with filled GT / prediction overlays, per-bone toggles, Dice table,
                     and the live atlas fit (where the templates matched on this image)
  3. NPY / NPZ     : open any .npy or .npz, list its arrays and render 1-D / 2-D arrays

Like main.py, this viewer only *reads* files (the atlas fit in tab 2 calls the same
image-processing code as run_task1.py so that its matching can be inspected).
"""
from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from core import BONES, ViewerError, auto_gt_dir, dice_score, get_images, get_mask, get_xray

HERE = Path(__file__).resolve().parent
DEFAULT_ATLAS = HERE / 'atlas' / 'carpal_atlas.npz'

# ---- theme -------------------------------------------------------------------
BG, CARD, INK, MUTED, LINE = '#eef1f5', '#ffffff', '#1f2a37', '#6b7686', '#dde3ea'
ACCENT, ACCENT_DARK, DARK = '#3b6fd8', '#2a55ad', '#161a22'
BONE_RGB = {'Capitate': (235, 72, 86), 'Scaphoid': (46, 184, 114), 'Lunate': (66, 133, 244)}
BONE_ZH = {'Capitate': '頭狀骨', 'Scaphoid': '舟狀骨', 'Lunate': '月狀骨'}
FONT = ('Segoe UI', 10)
FONT_B = ('Segoe UI', 10, 'bold')
FONT_H = ('Segoe UI', 17, 'bold')


# ---- rendering helpers (numpy / OpenCV, RGB) -----------------------------------
def to_u8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(finite, 1), np.percentile(finite, 99)
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max()) + 1e-6
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def colormap(a: np.ndarray, cmap: str) -> np.ndarray:
    u = to_u8(a)
    if cmap == 'gray':
        return np.repeat(u[..., None], 3, axis=2)
    cv_map = {'inferno': cv2.COLORMAP_INFERNO, 'viridis': cv2.COLORMAP_VIRIDIS,
              'twilight': cv2.COLORMAP_TWILIGHT_SHIFTED, 'jet': cv2.COLORMAP_JET}[cmap]
    return cv2.cvtColor(cv2.applyColorMap(u, cv_map), cv2.COLOR_BGR2RGB)


def shape_points(centre, radii: np.ndarray, scale: float = 1.0) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, len(radii), endpoint=False)
    pts = np.stack([centre[0] + np.cos(th) * radii * scale, centre[1] + np.sin(th) * radii * scale], 1)
    return np.round(pts).astype(np.int32)


def fill_overlay(rgb: np.ndarray, mask: np.ndarray, color, alpha: float) -> None:
    m = mask.astype(bool)
    rgb[m] = (rgb[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def outline(rgb: np.ndarray, mask: np.ndarray, color, thick: int = 2, dashed: bool = False) -> None:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not dashed:
        cv2.drawContours(rgb, cs, -1, color, thick, cv2.LINE_AA)
        return
    for c in cs:
        pts = c.reshape(-1, 2)
        for i in range(0, len(pts) - 1, 10):
            seg = pts[i:i + 6]
            cv2.polylines(rgb, [seg.reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)


def polar_plot(radii: dict, size=(420, 420)) -> np.ndarray:
    """Polar plot of the reference radii r(theta) of the three bones (image y axis down)."""
    w, h = size
    img = np.full((h, w, 3), 255, np.uint8)
    c = (w // 2, h // 2)
    rmax = max(float(r.max()) for r in radii.values()) * 1.08
    k = (min(w, h) / 2 - 22) / rmax
    for rr in (20, 40, 60, 80):
        if rr < rmax:
            cv2.circle(img, c, int(rr * k), (225, 229, 235), 1, cv2.LINE_AA)
            cv2.putText(img, f'{rr}px', (c[0] + int(rr * k) + 2, c[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 158, 170), 1)
    for a in range(0, 360, 45):
        t = np.radians(a)
        cv2.line(img, c, (int(c[0] + np.cos(t) * rmax * k), int(c[1] + np.sin(t) * rmax * k)), (232, 235, 240), 1)
    for b, r in radii.items():
        cv2.polylines(img, [shape_points(c, r * k).reshape(-1, 1, 2)], True, BONE_RGB[b], 2, cv2.LINE_AA)
    cv2.circle(img, c, 3, (60, 60, 60), -1)
    return img


# ---- widgets --------------------------------------------------------------------
class ImageCanvas(tk.Canvas):
    """A canvas that keeps an RGB numpy image fitted to its size."""

    def __init__(self, parent, placeholder='—', bg=DARK, **kw):
        super().__init__(parent, bg=bg, highlightthickness=0, **kw)
        self.rgb: np.ndarray | None = None
        self.placeholder = placeholder
        self.bind('<Configure>', lambda e: self.redraw())

    def show(self, rgb: np.ndarray | None):
        self.rgb = rgb
        self.redraw()

    def redraw(self):
        self.delete('all')
        w, h = max(20, self.winfo_width()), max(20, self.winfo_height())
        if self.rgb is None:
            self.create_text(w / 2, h / 2, text=self.placeholder, fill='#8b95a5', font=FONT)
            self.photo = None
            return
        im = Image.fromarray(self.rgb)
        im.thumbnail((w - 8, h - 8), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(im)
        self.create_image(w / 2, h / 2, image=self.photo, anchor='center')


def card(parent, title: str | None = None, subtitle: str | None = None) -> tuple[tk.Frame, tk.Frame]:
    outer = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)
    if title:
        head = tk.Frame(outer, bg=CARD)
        head.pack(fill='x', padx=12, pady=(9, 2))
        tk.Label(head, text=title, bg=CARD, fg=INK, font=FONT_B).pack(side='left')
        if subtitle:
            tk.Label(head, text=subtitle, bg=CARD, fg=MUTED, font=('Segoe UI', 9)).pack(side='right')
    body = tk.Frame(outer, bg=CARD)
    body.pack(fill='both', expand=True, padx=8, pady=(2, 8))
    return outer, body


def button(parent, text, cmd, primary=False):
    return tk.Button(parent, text=text, command=cmd, relief='flat', cursor='hand2', font=FONT,
                     bg=ACCENT if primary else '#e4e9f0', fg='white' if primary else INK,
                     activebackground=ACCENT_DARK if primary else '#cfd8e3', padx=12, pady=4, bd=0)


# ---- tab 1: atlas ----------------------------------------------------------------
class AtlasTab(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=BG)
        self.app = app
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x', padx=14, pady=(10, 6))
        tk.Label(bar, text='Atlas 檔案', bg=BG, fg=INK, font=FONT).pack(side='left')
        tk.Entry(bar, textvariable=app.atlas_path, font=FONT, relief='solid', bd=1, width=70).pack(side='left', padx=8, ipady=3)
        button(bar, '選擇 .npz', self.pick).pack(side='left')
        button(bar, '重新載入', self.load, primary=True).pack(side='left', padx=6)
        self.cmap = tk.StringVar(value='gray')
        tk.Label(bar, text='色彩', bg=BG, fg=MUTED, font=FONT).pack(side='left', padx=(18, 4))
        cb = ttk.Combobox(bar, textvariable=self.cmap, values=['gray', 'inferno', 'viridis', 'jet'], width=9, state='readonly')
        cb.pack(side='left')
        cb.bind('<<ComboboxSelected>>', lambda e: self.render())
        self.show_shapes = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text='疊上參考形狀', variable=self.show_shapes, command=self.render).pack(side='left', padx=10)

        grid = tk.Frame(self, bg=BG)
        grid.pack(fill='both', expand=True, padx=14, pady=(0, 10))
        grid.grid_columnconfigure(0, weight=5, uniform='a')
        grid.grid_columnconfigure(1, weight=4, uniform='a')
        grid.grid_rowconfigure(0, weight=3)
        grid.grid_rowconfigure(1, weight=2)

        c, body = card(grid, '整體腕骨模板 (whole-carpus template)', 'NCC 定位用；十字＝各骨中心位移')
        c.grid(row=0, column=0, sticky='nsew', padx=(0, 8), pady=(0, 8))
        self.whole = ImageCanvas(body, '尚未載入 atlas')
        self.whole.pack(fill='both', expand=True)

        c, body = card(grid, '參考形狀 r(θ)', '極座標圖，72 個角度')
        c.grid(row=0, column=1, sticky='nsew', pady=(0, 8))
        self.polar = ImageCanvas(body, '', bg=CARD)
        self.polar.pack(fill='both', expand=True)

        bones = tk.Frame(grid, bg=BG)
        bones.grid(row=1, column=0, sticky='nsew', padx=(0, 8))
        self.bone_canvas = {}
        for i, b in enumerate(BONES):
            bones.grid_columnconfigure(i, weight=1, uniform='b')
            c, body = card(bones, f'{b}（{BONE_ZH[b]}）模板')
            c.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 6, 0))
            bones.grid_rowconfigure(0, weight=1)
            cv = ImageCanvas(body)
            cv.pack(fill='both', expand=True)
            self.bone_canvas[b] = cv

        c, body = card(grid, 'Atlas 內容')
        c.grid(row=1, column=1, sticky='nsew')
        self.info = ttk.Treeview(body, columns=('shape', 'dtype', 'value'), show='tree headings', height=8)
        for col, w in (('#0', 150), ('shape', 90), ('dtype', 70), ('value', 230)):
            self.info.heading(col, text={'#0': 'key', 'shape': 'shape', 'dtype': 'dtype', 'value': '摘要'}[col])
            self.info.column(col, width=w, anchor='w')
        self.info.pack(fill='both', expand=True)
        self.atlas: dict | None = None

    def pick(self):
        p = filedialog.askopenfilename(title='選擇 atlas .npz', filetypes=[('NumPy archive', '*.npz')])
        if p:
            self.app.atlas_path.set(p)
            self.load()

    def load(self):
        try:
            with np.load(self.app.atlas_path.get(), allow_pickle=False) as z:
                self.atlas = {k: z[k] for k in z.files}
        except (OSError, ValueError) as err:
            messagebox.showerror('讀取失敗', str(err))
            return
        self.app.atlas = self.atlas
        self.info.delete(*self.info.get_children())
        for k, v in self.atlas.items():
            if v.size <= 4:
                s = np.array2string(np.round(v, 2), separator=', ')
            else:
                s = f'min {v.min():.2f}  max {v.max():.2f}  mean {v.mean():.2f}'
            self.info.insert('', 'end', text=k, values=(str(v.shape), str(v.dtype), s))
        self.render()
        self.app.set_status(f'Atlas 已載入：{len(self.atlas)} 個陣列')

    def render(self):
        a = self.atlas
        if not a:
            return
        cm = self.cmap.get()
        whole = colormap(a['tmpl'], cm)
        whole = cv2.resize(whole, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        H, W = a['tmpl'].shape
        c0 = np.array([W / 2, H / 2]) * 2
        cv2.drawMarker(whole, tuple(int(v) for v in c0), (255, 214, 10), cv2.MARKER_TILTED_CROSS, 18, 2)
        for b in BONES:
            cb = c0 + a[f'{b}_offset'] * 2
            if self.show_shapes.get():
                cv2.polylines(whole, [shape_points(cb, a[f'{b}_radius'], 2).reshape(-1, 1, 2)], True, BONE_RGB[b], 3, cv2.LINE_AA)
            cv2.drawMarker(whole, tuple(int(v) for v in cb), BONE_RGB[b], cv2.MARKER_CROSS, 22, 3)
            cv2.putText(whole, b, (int(cb[0]) - 40, int(cb[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BONE_RGB[b], 2, cv2.LINE_AA)
        self.whole.show(whole)
        for b in BONES:
            t = colormap(a[f'{b}_tmpl'], cm)
            t = cv2.resize(t, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            h = t.shape[0] // 2
            if self.show_shapes.get():
                cv2.polylines(t, [shape_points((h, h), a[f'{b}_radius'], 2).reshape(-1, 1, 2)], True, BONE_RGB[b], 3, cv2.LINE_AA)
            cv2.drawMarker(t, (h, h), BONE_RGB[b], cv2.MARKER_CROSS, 20, 2)
            self.bone_canvas[b].show(t)
        self.polar.show(polar_plot({b: a[f'{b}_radius'] for b in BONES}))


# ---- tab 2: X-ray & masks --------------------------------------------------------------
class MaskTab(tk.Frame):
    MODES = ('GT', 'Pred', 'Pred 2', 'Atlas fit')

    def __init__(self, parent, app):
        super().__init__(parent, bg=BG)
        self.app = app
        self.images: list[Path] = []
        self.index = 0
        self.gray = None
        self.fit_cache: dict = {}

        paths = tk.Frame(self, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        paths.pack(fill='x', padx=14, pady=(10, 6))
        paths.grid_columnconfigure(1, weight=1)
        self.vars = {'X-ray': app.xray_dir, 'GT': app.gt_dir, 'Pred': app.pred_dir, 'Pred 2': app.pred2_dir}
        for r, (name, var) in enumerate(self.vars.items()):
            tk.Label(paths, text={'X-ray': 'X-ray 影像', 'GT': 'GT Masks', 'Pred': '預測 1（實線）', 'Pred 2': '預測 2（虛線）'}[name],
                     bg=CARD, fg=INK, font=FONT, width=13, anchor='w').grid(row=r, column=0, padx=(12, 4), pady=3, sticky='w')
            tk.Entry(paths, textvariable=var, font=FONT, relief='solid', bd=1).grid(row=r, column=1, sticky='ew', pady=3, ipady=2)
            button(paths, '選擇', lambda v=var, n=name: self.pick(v, n)).grid(row=r, column=2, padx=(6, 12), pady=3)

        nav = tk.Frame(self, bg=BG)
        nav.pack(fill='x', padx=14, pady=(0, 6))
        button(nav, '◀', lambda: self.step(-1)).pack(side='left')
        button(nav, '▶', lambda: self.step(1)).pack(side='left', padx=(4, 10))
        self.sel = ttk.Combobox(nav, state='readonly', width=12)
        self.sel.pack(side='left')
        self.sel.bind('<<ComboboxSelected>>', self.jump)
        self.counter = tk.Label(nav, text='— / —', bg=BG, fg=MUTED, font=FONT)
        self.counter.pack(side='left', padx=8)
        self.show = {b: tk.BooleanVar(value=True) for b in BONES}
        for b in BONES:
            ttk.Checkbutton(nav, text=b, variable=self.show[b], command=self.render).pack(side='left', padx=4)
        self.layer = {m: tk.BooleanVar(value=m in ('GT', 'Pred')) for m in self.MODES}
        tk.Label(nav, text='｜圖層', bg=BG, fg=MUTED, font=FONT).pack(side='left', padx=(8, 2))
        for m in self.MODES:
            ttk.Checkbutton(nav, text=m, variable=self.layer[m], command=self.render).pack(side='left', padx=3)
        self.alpha = tk.DoubleVar(value=0.30)
        ttk.Scale(nav, from_=0.0, to=0.7, variable=self.alpha, command=lambda e: self.render(), length=110).pack(side='right')
        tk.Label(nav, text='填色透明度', bg=BG, fg=MUTED, font=FONT).pack(side='right', padx=4)
        button(nav, '載入', self.load, primary=True).pack(side='right', padx=8)

        main = tk.Frame(self, bg=BG)
        main.pack(fill='both', expand=True, padx=14, pady=(0, 10))
        main.grid_columnconfigure(0, weight=3, uniform='m')
        main.grid_columnconfigure(1, weight=3, uniform='m')
        main.grid_columnconfigure(2, weight=2, uniform='m')
        main.grid_rowconfigure(0, weight=1)
        c, body = card(main, '疊圖（全圖）', '填色＝GT；實線＝預測 1；虛線＝預測 2')
        c.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        self.full = ImageCanvas(body, '請載入 X-ray 資料夾')
        self.full.pack(fill='both', expand=True)
        c, body = card(main, '腕骨區放大', '黃色＝atlas 參考形狀（Atlas fit）')
        c.grid(row=0, column=1, sticky='nsew', padx=(0, 8))
        self.zoom = ImageCanvas(body)
        self.zoom.pack(fill='both', expand=True)

        side = tk.Frame(main, bg=BG)
        side.grid(row=0, column=2, sticky='nsew')
        c, body = card(side, 'Dice coefficient')
        c.pack(fill='x')
        self.table = ttk.Treeview(body, columns=('p1', 'p2'), show='tree headings', height=4)
        self.table.heading('#0', text='Bone')
        self.table.heading('p1', text='預測 1')
        self.table.heading('p2', text='預測 2')
        for col, w in (('#0', 120), ('p1', 80), ('p2', 80)):
            self.table.column(col, width=w, anchor='center' if col != '#0' else 'w')
        self.table.pack(fill='x')
        c, body = card(side, '圖例')
        c.pack(fill='x', pady=(8, 0))
        for b in BONES:
            row = tk.Frame(body, bg=CARD)
            row.pack(fill='x', pady=1)
            tk.Label(row, text='  ', bg='#%02x%02x%02x' % BONE_RGB[b]).pack(side='left', padx=(4, 6))
            tk.Label(row, text=f'{b}（{BONE_ZH[b]}）', bg=CARD, fg=INK, font=FONT).pack(side='left')
        c, body = card(side, '說明')
        c.pack(fill='both', expand=True, pady=(8, 0))
        self.note = tk.Label(body, text='', bg=CARD, fg=MUTED, font=('Segoe UI', 9), justify='left', anchor='nw', wraplength=260)
        self.note.pack(fill='both', expand=True)

    def pick(self, var, name):
        p = filedialog.askdirectory(title=f'選擇 {name} 資料夾')
        if p:
            var.set(p)
            if name == 'X-ray' and not self.app.gt_dir.get():
                g = auto_gt_dir(p)
                if g:
                    self.app.gt_dir.set(str(g))
            self.load()

    def load(self):
        try:
            self.images = get_images(self.app.xray_dir.get())
        except (ViewerError, OSError) as err:
            messagebox.showerror('載入失敗', str(err))
            return
        self.sel['values'] = [p.name for p in self.images]
        self.index = min(self.index, len(self.images) - 1)
        self.fit_cache.clear()
        self.refresh()

    def step(self, d):
        if self.images:
            self.index = (self.index + d) % len(self.images)
            self.refresh()

    def jump(self, _e=None):
        names = [p.name for p in self.images]
        if self.sel.get() in names:
            self.index = names.index(self.sel.get())
            self.refresh()

    def masks_from(self, root: str, stem: str):
        root = root.strip()
        out = {}
        for b in BONES:
            m, _ = get_mask(root or None, b, stem, self.gray.shape)
            out[b] = m
        return out

    def atlas_fit(self, stem: str):
        if stem in self.fit_cache:
            return self.fit_cache[stem]
        if self.app.atlas is None:
            self.app.tabs['atlas'].load()
        if self.app.atlas is None:
            return None
        from carpal_atlas import segment_wrist_atlas
        _, dbg = segment_wrist_atlas(self.gray, self.app.atlas, return_debug=True)
        self.fit_cache[stem] = dbg
        return dbg

    def refresh(self):
        if not self.images:
            return
        p = self.images[self.index]
        self.sel.set(p.name)
        self.counter.config(text=f'{self.index + 1} / {len(self.images)}')
        self.gray = get_xray(p)
        self.gt = self.masks_from(self.app.gt_dir.get(), p.stem)
        self.p1 = self.masks_from(self.app.pred_dir.get(), p.stem)
        self.p2 = self.masks_from(self.app.pred2_dir.get(), p.stem)
        self.table.delete(*self.table.get_children())
        sums = [[], []]
        for b in BONES:
            vals = []
            for k, pm in enumerate((self.p1, self.p2)):
                if self.gt[b] is not None and pm[b] is not None:
                    d = dice_score(pm[b], self.gt[b])
                    sums[k].append(d)
                    vals.append(f'{d:.4f}')
                else:
                    vals.append('N/A')
            self.table.insert('', 'end', text=b, values=vals)
        self.table.insert('', 'end', text='Mean', values=[f'{np.mean(s):.4f}' if len(s) == 3 else 'N/A' for s in sums])
        self.render()
        self.app.set_status(f'{p.name}  |  {len(self.images)} 張影像')

    def render(self):
        if self.gray is None:
            return
        rgb = np.repeat(self.gray[..., None], 3, axis=2).copy()
        a = float(self.alpha.get())
        on = [b for b in BONES if self.show[b].get()]
        if self.layer['GT'].get():
            for b in on:
                if self.gt[b] is not None:
                    fill_overlay(rgb, self.gt[b], BONE_RGB[b], a)
        if self.layer['Pred'].get():
            for b in on:
                if self.p1[b] is not None:
                    outline(rgb, self.p1[b], BONE_RGB[b], 2)
        if self.layer['Pred 2'].get():
            for b in on:
                if self.p2[b] is not None:
                    outline(rgb, self.p2[b], tuple(int(v * 0.6) for v in BONE_RGB[b]), 2, dashed=True)
        note = ['填色：GT（可調透明度）', '實線：預測 1', '虛線：預測 2']
        if self.layer['Atlas fit'].get():
            dbg = self.atlas_fit(self.images[self.index].stem)
            if dbg is not None:
                t, s = dbg['global']
                for b in on:
                    cv2.polylines(rgb, [dbg['prior'][b].reshape(-1, 1, 2)], True, (255, 214, 10), 1, cv2.LINE_AA)
                    c = dbg['centres'][b]
                    cv2.drawMarker(rgb, (int(c[0]), int(c[1])), (255, 214, 10), cv2.MARKER_CROSS, 14, 2)
                note.append(f'Atlas fit：尺度 s = {s:.2f}，中心 = ({t[0]:.0f}, {t[1]:.0f})')
        self.note.config(text='\n'.join(note))
        self.full.show(rgb)
        ys, xs = np.nonzero(sum((m.astype(np.uint8) for m in self.gt.values() if m is not None), np.zeros_like(self.gray)))
        if len(xs):
            cx, cy = int(xs.mean()), int(ys.mean())
        else:
            cx, cy = rgb.shape[1] // 2, rgb.shape[0] // 2
        r = 150
        y0, x0 = max(0, cy - r), max(0, cx - r)
        crop = rgb[y0:cy + r, x0:cx + r]
        self.zoom.show(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))


# ---- tab 3: generic npy / npz inspector -----------------------------------------------
class NpyTab(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=BG)
        self.app = app
        self.arrays: dict[str, np.ndarray] = {}
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x', padx=14, pady=(10, 6))
        button(bar, '開啟 .npy / .npz', self.open, primary=True).pack(side='left')
        self.path = tk.Label(bar, text='尚未開啟檔案', bg=BG, fg=MUTED, font=FONT)
        self.path.pack(side='left', padx=10)
        self.cmap = tk.StringVar(value='gray')
        cb = ttk.Combobox(bar, textvariable=self.cmap, values=['gray', 'inferno', 'viridis', 'twilight', 'jet'], width=9, state='readonly')
        cb.pack(side='right')
        cb.bind('<<ComboboxSelected>>', lambda e: self.render())
        tk.Label(bar, text='色彩', bg=BG, fg=MUTED, font=FONT).pack(side='right', padx=4)
        self.xray_under = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text='2-D 遮罩疊在目前 X-ray 上', variable=self.xray_under, command=self.render).pack(side='right', padx=12)

        main = tk.Frame(self, bg=BG)
        main.pack(fill='both', expand=True, padx=14, pady=(0, 10))
        main.grid_columnconfigure(0, weight=1, uniform='n')
        main.grid_columnconfigure(1, weight=3, uniform='n')
        main.grid_rowconfigure(0, weight=1)
        c, body = card(main, '陣列')
        c.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        self.tree = ttk.Treeview(body, columns=('shape', 'dtype'), show='tree headings')
        self.tree.heading('#0', text='key')
        self.tree.heading('shape', text='shape')
        self.tree.heading('dtype', text='dtype')
        self.tree.column('#0', width=150)
        self.tree.column('shape', width=90)
        self.tree.column('dtype', width=70)
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', lambda e: self.render())
        self.stats = tk.Label(body, text='', bg=CARD, fg=INK, font=('Consolas', 9), justify='left', anchor='w')
        self.stats.pack(fill='x', pady=(6, 0))
        c, body = card(main, '預覽')
        c.grid(row=0, column=1, sticky='nsew')
        self.view = ImageCanvas(body, '選擇左側陣列', bg=CARD)
        self.view.pack(fill='both', expand=True)

    def open(self, path: str | None = None):
        path = path or filedialog.askopenfilename(title='開啟 NumPy 檔案', filetypes=[('NumPy', '*.npy *.npz')])
        if not path:
            return
        try:
            if path.endswith('.npz'):
                with np.load(path, allow_pickle=False) as z:
                    self.arrays = {k: z[k] for k in z.files}
            else:
                self.arrays = {Path(path).stem: np.load(path, allow_pickle=False)}
        except (OSError, ValueError) as err:
            messagebox.showerror('讀取失敗', str(err))
            return
        self.path.config(text=path)
        self.tree.delete(*self.tree.get_children())
        for k, v in self.arrays.items():
            self.tree.insert('', 'end', iid=k, text=k, values=(str(v.shape), str(v.dtype)))
        first = next(iter(self.arrays))
        self.tree.selection_set(first)
        self.render()

    def render(self):
        sel = self.tree.selection()
        if not sel:
            return
        a = self.arrays[sel[0]]
        vals = np.unique(a) if a.size < 5_000_000 else np.array([])
        info = [f'shape  {a.shape}', f'dtype  {a.dtype}']
        if a.size and a.dtype.kind in 'biuf':
            info += [f'min    {a.min():.4g}', f'max    {a.max():.4g}', f'mean   {a.mean():.4g}']
            if vals.size <= 4:
                info.append(f'values {vals.tolist()}')
                if a.ndim == 2:
                    info.append(f'前景像素 {int((a > 0).sum())}')
        self.stats.config(text='\n'.join(info))
        if a.ndim == 2:
            mask_like = vals.size <= 3 and a.dtype.kind in 'biu' or a.dtype == bool
            gray = self.app.tabs['masks'].gray
            if mask_like and self.xray_under.get() and gray is not None and gray.shape == a.shape:
                rgb = np.repeat(gray[..., None], 3, axis=2).copy()
                fill_overlay(rgb, a > 0, (255, 80, 80), 0.4)
                outline(rgb, a > 0, (255, 60, 60), 2)
            else:
                rgb = colormap(a, self.cmap.get())
                if max(a.shape) < 400:
                    k = 400 // max(a.shape) + 1
                    rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST if mask_like else cv2.INTER_CUBIC)
            self.view.show(rgb)
        elif a.ndim == 1 and a.size >= 8:
            if a.size in (36, 72, 144, 360):
                self.view.show(polar_plot({'Capitate': a}, (460, 460)))
            else:
                self.view.show(self.line_plot(a))
        else:
            self.view.show(None)
            self.view.placeholder = '此陣列無法以影像呈現'
            self.view.redraw()

    @staticmethod
    def line_plot(a: np.ndarray, size=(560, 320)) -> np.ndarray:
        w, h = size
        img = np.full((h, w, 3), 255, np.uint8)
        lo, hi = float(a.min()), float(a.max())
        span = hi - lo or 1
        xs = np.linspace(30, w - 10, len(a))
        ys = h - 25 - (a - lo) / span * (h - 50)
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)], False, ACCENT_RGB, 2, cv2.LINE_AA)
        cv2.putText(img, f'{hi:.3g}', (2, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
        cv2.putText(img, f'{lo:.3g}', (2, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
        return img


ACCENT_RGB = (59, 111, 216)


# ---- application -------------------------------------------------------------------------
class AtlasViewer(tk.Tk):
    def __init__(self, xrays='', gt='', pred='', pred2='', atlas=''):
        super().__init__()
        self.title('Carpal Atlas & Mask Viewer — Task 1')
        self.geometry('1440x880')
        self.minsize(1180, 760)
        self.configure(bg=BG)
        style = ttk.Style(self)
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(18, 7), font=FONT_B, background='#dfe5ec', foreground=MUTED)
        style.map('TNotebook.Tab', background=[('selected', CARD)], foreground=[('selected', ACCENT_DARK)])
        style.configure('Treeview', rowheight=24, font=FONT, fieldbackground=CARD)
        style.configure('Treeview.Heading', font=FONT_B)
        style.configure('TCheckbutton', background=BG, font=FONT)

        self.atlas_path = tk.StringVar(value=atlas or str(DEFAULT_ATLAS))
        self.xray_dir = tk.StringVar(value=xrays)
        self.gt_dir = tk.StringVar(value=gt)
        self.pred_dir = tk.StringVar(value=pred)
        self.pred2_dir = tk.StringVar(value=pred2)
        self.atlas: dict | None = None
        self.status = tk.StringVar(value='就緒')

        head = tk.Frame(self, bg=CARD)
        head.pack(fill='x')
        tk.Label(head, text='Carpal Atlas & Mask Viewer', bg=CARD, fg=INK, font=FONT_H).pack(side='left', padx=(20, 10), pady=12)
        tk.Label(head, text='Task 1 · 參考模板、形狀與分割結果視覺化', bg=CARD, fg=MUTED, font=FONT).pack(side='left', pady=(16, 10))
        tk.Frame(self, bg=ACCENT, height=3).pack(fill='x')

        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True, padx=8, pady=(8, 0))
        self.notebook = nb
        self.tabs = {'atlas': AtlasTab(nb, self), 'masks': MaskTab(nb, self), 'npy': NpyTab(nb, self)}
        nb.add(self.tabs['atlas'], text='  ① Atlas  ')
        nb.add(self.tabs['masks'], text='  ② X-ray & Masks  ')
        nb.add(self.tabs['npy'], text='  ③ NPY / NPZ  ')

        foot = tk.Frame(self, bg=BG)
        foot.pack(fill='x', padx=16, pady=6)
        tk.Label(foot, textvariable=self.status, bg=BG, fg=MUTED, font=('Segoe UI', 9)).pack(side='left')
        tk.Label(foot, text='只讀取檔案，不修改任何資料', bg=BG, fg=MUTED, font=('Segoe UI', 9)).pack(side='right')

        if Path(self.atlas_path.get()).is_file():
            self.after(100, self.tabs['atlas'].load)
        if xrays:
            if not gt:
                g = auto_gt_dir(xrays)
                if g:
                    self.gt_dir.set(str(g))
            self.after(150, self.tabs['masks'].load)

    def set_status(self, text: str):
        self.status.set(text)


def main():
    ap = argparse.ArgumentParser(description='Visualise the carpal atlas, X-ray masks and .npy/.npz files')
    ap.add_argument('--xrays', default='')
    ap.add_argument('--gt', default='')
    ap.add_argument('--pred', default='')
    ap.add_argument('--pred2', default='')
    ap.add_argument('--atlas', default='')
    a = ap.parse_args()
    AtlasViewer(a.xrays, a.gt, a.pred, a.pred2, a.atlas).mainloop()


if __name__ == '__main__':
    main()

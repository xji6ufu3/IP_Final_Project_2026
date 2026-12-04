"""Input/output and evaluation for the 2026 Wrist X-ray coursework viewer.

GT is only used for evaluation; the GUI never runs student code.
No network access and no fixed path to a laboratory server.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

BONES = ('Capitate', 'Scaphoid', 'Lunate')  # display order, independent folders
IMAGE_SUFFIXES = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff'}


class ViewerError(Exception):
    pass


def resolve_xray_dir(folder: str | Path) -> Path:
    root = Path(folder).expanduser().resolve()
    if (root / 'images').is_dir():
        return root / 'images'
    if root.is_dir():
        return root
    raise ViewerError(f'X-ray 資料夾不存在：{root}')


def auto_gt_dir(folder: str | Path) -> Path | None:
    root = Path(folder).expanduser().resolve()
    possible = [root / 'GT', root.parent / 'GT']
    for candidate in possible:
        if all((candidate / bone).is_dir() for bone in BONES):
            return candidate
    return None


def get_images(folder: str | Path) -> list[Path]:
    images_dir = resolve_xray_dir(folder)
    images = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        raise ViewerError(f'找不到 X-ray 圖片：{images_dir}')
    def sort_key(p: Path) -> tuple:
        return (0, int(p.stem), p.suffix.lower()) if p.stem.isdigit() else (1, p.stem.lower(), p.suffix.lower())
    return sorted(images, key=sort_key)


def get_xray(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as im:
            if im.mode in {'L','RGB','RGBA','P'}:
                return np.asarray(im.convert('L'), dtype=np.uint8).copy()
            a = np.asarray(im, dtype=np.float32)
            if a.ndim == 3:
                return np.asarray(im.convert('L'), dtype=np.uint8).copy()
            lo, hi = np.percentile(a, (0.5, 99.5))
            return np.asarray(np.clip((a-lo) / max(hi-lo,1e-7)*255,0,255), dtype=np.uint8)
    except (OSError, ValueError) as err:
        raise ViewerError(f'讀取 X-ray 失敗：{path.name}，{err}') from err


def get_mask(folder: str | Path | None, bone: str, image_id: str, size: tuple[int,int]) -> tuple[np.ndarray | None, str]:
    if not folder:
        return None, '尚未載入'
    mask_file = Path(folder) / bone / f'{image_id}.npy'
    if not mask_file.is_file():
        return None, f'找不到 {bone}/{image_id}.npy'
    try:
        a = np.load(mask_file, allow_pickle=False)
    except (OSError, ValueError) as err:
        return None, f'讀取失敗：{err}'
    if a.ndim != 2 or a.shape != size:
        return None, f'尺寸錯誤：{a.shape}，應為 {size}'
    if a.dtype.kind not in 'bifu' or not np.isfinite(a).all():
        return None, f'資料型別或數值錯誤：{a.dtype}'
    values = np.unique(a)
    if not np.isin(values, [0,1,255]).all():
        return None, f'必須為二值 0/1 或 0/255，收到 {values[:6]}'
    return a.astype(bool), 'OK'


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape != gt.shape:
        raise ViewerError(f'Pred/GT 尺寸不同：{pred.shape} vs {gt.shape}')
    a, b = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    return 1.0 if denom == 0 else 2.0*int(np.logical_and(a,b).sum())/denom


def render_mask_view(gray: np.ndarray, gt: np.ndarray | None, pred: np.ndarray | None,
                     gt_alpha: float = 0.22) -> Image.Image:
    """Green semi-transparent GT region/outline; red prediction outline.

    Bones remain independent; no merging into mutually exclusive labels.
    """
    rgb = np.repeat(gray[..., None],3,axis=2).copy()
    if gt is not None:
        green = np.array([37, 189, 102], dtype=np.float32)
        rgb[gt] = np.clip(rgb[gt]*(1-gt_alpha) + green*gt_alpha, 0,255).astype(np.uint8)
    if gt is not None:
        contours,_ = cv2.findContours(gt.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb,contours,-1,(25,185,87),2,lineType=cv2.LINE_AA)
    if pred is not None:
        contours,_ = cv2.findContours(pred.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb,contours,-1,(236,54,65),2,lineType=cv2.LINE_AA)
    return Image.fromarray(rgb,'RGB')


def evaluate_image(xray_file: Path, gt_dir: str | Path | None,
                   pred_dir: str | Path | None) -> dict[str, Any]:
    gray = get_xray(xray_file)
    out: dict[str, Any] = {'image_id': xray_file.stem}
    issues: list[str] = []
    scored: list[float] = []
    for bone in BONES:
        gt, gs = get_mask(gt_dir,bone,xray_file.stem,gray.shape)
        pred, ps = get_mask(pred_dir,bone,xray_file.stem,gray.shape)
        score = dice_score(pred,gt) if pred is not None and gt is not None else None
        out[f'{bone.lower()}_dice'] = score
        if score is not None: scored.append(score)
        if gt_dir and gs != 'OK': issues.append(f'GT {bone}: {gs}')
        if pred_dir and ps != 'OK': issues.append(f'Pred {bone}: {ps}')
    out['mean_dice'] = sum(scored)/3 if len(scored)==3 else None
    out['status'] = '; '.join(issues) if issues else ('OK' if scored else 'N/A')
    return out


def export_dice_csv(path: str | Path, images: list[Path], gt_dir: str | Path | None,
                    pred_dir: str | Path | None) -> int:
    names = ['image_id','capitate_dice','scaphoid_dice','lunate_dice','mean_dice','status']
    count = 0
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=names)
        writer.writeheader()
        for image in images:
            try:
                row = evaluate_image(image,gt_dir,pred_dir)
            except ViewerError as err:
                row={'image_id':image.stem,'status':str(err)}
            if row.get('mean_dice') is not None:
                count += 1
            writer.writerow({col:(f'{row[col]:.6f}' if isinstance(row.get(col),float) else row.get(col,'')) for col in names})
    return count


# Diagnostic helpers. Never read ground truth as student predictions.
def same_folder(a: str | Path | None, b: str | Path | None) -> bool:
    if not a or not b:
        return False
    return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


def inspect_mask_root(folder: str | Path | None, images: list[Path], name: str) -> list[str]:
    lines = [f"[{name}] {folder or '(not selected)'}"]
    if not folder:
        lines.append('  Not selected: contours and Dice from this source are unavailable.')
        return lines
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        lines.append(f'  ERROR: folder does not exist: {root}')
        return lines
    subdirs = sorted(p.name for p in root.iterdir() if p.is_dir())
    lines.append(f'  Subfolders found: {", ".join(subdirs[:20]) if subdirs else "(none)"}')
    all_good = True
    for bone in BONES:
        d = root / bone
        if not d.is_dir():
            all_good = False
            lines.append(f'  {bone}: MISSING DIRECTORY: {d}')
            continue
        names = sorted(p.stem for p in d.glob('*.npy') if p.is_file())
        missing = [p.stem for p in images if not (d / (p.stem + '.npy')).is_file()]
        if missing:
            all_good = False
        lines.append(f'  {bone}: {len(names)} npy file(s); matching {len(images)-len(missing)}/{len(images)} X-rays')
        if missing:
            lines.append(f'    Missing examples: {", ".join(missing[:5])}')
            lines.append(f'    Expected path: {d / (missing[0] + ".npy")}')
            lines.append(f'    Existing names: {", ".join(names[:8]) if names else "(none)"}')
        elif images:
            try:
                img_shape = get_xray(images[0]).shape
                _, detail = get_mask(root, bone, images[0].stem, img_shape)
                lines.append(f'    First mask check: {detail}; X-ray shape: {img_shape}')
                if detail != 'OK':
                    all_good = False
            except ViewerError as e:
                lines.append(f'    First image ERROR: {e}')
                all_good = False
    if all_good:
        lines.append('  PASS: root folders and matching mask filenames look correct.')
    else:
        lines.append('  ACTION: select the parent folder containing Capitate, Scaphoid and Lunate.')
    return lines


def inspect_all_paths(images: list[Path], gt: str | Path | None, pred: str | Path | None) -> str:
    lines = ['Wrist X-ray Viewer - Input Folder Check', '='*48]
    lines.append(f'X-rays: {len(images)} image(s)')
    if images:
        lines.append(f'  First X-ray: {images[0]}')
        lines.append(f'  Last X-ray: {images[-1].name}')
    lines += [''] + inspect_mask_root(gt, images, 'GROUND TRUTH')
    lines += [''] + inspect_mask_root(pred, images, 'STUDENT PREDICTION')
    if same_folder(gt,pred):
        lines += ['', 'CRITICAL: GT and Prediction paths are identical.',
                  'Do not use GT as the predicted segmentation. Clear Prediction until student output exists.']
    lines += ['', 'Expected layout:', '  images/0.bmp or 0.png',
              '  GT/Capitate/0.npy, GT/Scaphoid/0.npy, GT/Lunate/0.npy',
              '  Student_Output/Capitate/0.npy, etc. (student algorithm output)']
    return '\n'.join(lines)

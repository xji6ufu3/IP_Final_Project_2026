"""Textbook (Gonzalez & Woods, DIP 4th ed.) operators used by the B-group experiments.

Every function takes / returns plain numpy images; only numpy, scipy and OpenCV are used.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, signal

CLAHE = cv2.createCLAHE(2.0, (8, 8))


def _u8(x):
    x = x.astype(np.float32)
    x = (x - x.min()) / (x.max() - x.min() + 1e-6) * 255
    return np.clip(x, 0, 255).astype(np.uint8)


def _finish(u8, sigma=2.0, clahe=True):
    e = CLAHE.apply(u8) if clahe else u8
    return cv2.GaussianBlur(e.astype(np.float32), (0, 0), sigma)


# ---- Ch3: intensity transformations / histogram processing / spatial filtering ----------
def gamma(gray, g):
    return _finish(_u8(255.0 * (gray / 255.0) ** g))


_REF_CDF = None


def set_reference_histogram(grays):
    """Reference histogram = mean histogram of unlabeled images (no GT)."""
    global _REF_CDF
    h = np.mean([np.bincount(g.ravel(), minlength=256) / g.size for g in grays], 0)
    _REF_CDF = np.cumsum(h)


def hist_specification(gray, clahe=False):
    """Histogram matching (specification) of `gray` to the reference histogram (Sec. 3.3)."""
    cdf = np.cumsum(np.bincount(gray.ravel(), minlength=256)) / gray.size
    lut = np.searchsorted(_REF_CDF, cdf).clip(0, 255).astype(np.uint8)
    return _finish(lut[gray], clahe=clahe)


def global_equalization(gray):
    return _finish(cv2.equalizeHist(gray), clahe=False)


def unsharp(gray, k=1.0, sigma_blur=5.0):
    """Unsharp masking / high-boost filtering (k=1: unsharp, k>1: high-boost)."""
    s = _finish(gray)
    return s + k * (s - cv2.GaussianBlur(s, (0, 0), sigma_blur))


def median_then(gray, ksize=5):
    return _finish(cv2.medianBlur(gray, ksize), sigma=1.0)


# ---- Ch4: frequency-domain filtering ----------------------------------------------------
def _freq_filter(img, H):
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))


def _dist(shape):
    M, N = shape
    u = np.arange(M) - M / 2
    v = np.arange(N) - N / 2
    return np.sqrt(u[:, None] ** 2 + v[None] ** 2)


def homomorphic(gray, gl=0.5, gh=1.5, c=1.0, d0=30.0):
    """Homomorphic filtering (Sec. 4.9): log -> Gaussian high-emphasis -> exp."""
    z = np.log1p(gray.astype(np.float32))
    D = _dist(gray.shape)
    H = (gh - gl) * (1 - np.exp(-c * D ** 2 / d0 ** 2)) + gl
    return _finish(_u8(np.expm1(_freq_filter(z, H))))


def high_freq_emphasis(gray, a=0.5, b=1.5, d0=40.0, n=2):
    """Butterworth high-frequency-emphasis filter H = a + b * HP_BW (Sec. 4.9)."""
    D = _dist(gray.shape)
    hp = 1.0 / (1.0 + (d0 / (D + 1e-6)) ** (2 * n))
    return _finish(_u8(_freq_filter(gray.astype(np.float32), a + b * hp)))


# ---- Ch5: restoration in the presence of noise ----------------------------------------
def adaptive_median(gray, smax=7):
    """Adaptive median filter (Sec. 5.3), window grows 3..smax."""
    g = gray.astype(np.int16)
    out = g.copy()
    done = np.zeros(g.shape, bool)
    for s in range(3, smax + 1, 2):
        zmed = ndimage.median_filter(g, s)
        zmin = ndimage.minimum_filter(g, s)
        zmax = ndimage.maximum_filter(g, s)
        stageA = (zmed > zmin) & (zmed < zmax) & ~done
        keep = stageA & (g > zmin) & (g < zmax)
        out[stageA & ~keep] = zmed[stageA & ~keep]
        done |= stageA
    out[~done] = ndimage.median_filter(g, smax)[~done]
    return _finish(out.astype(np.uint8), sigma=1.0)


def wiener(gray, k=5):
    return _finish(_u8(signal.wiener(gray.astype(np.float64), k)), sigma=1.0)


# ---- Ch7: wavelets ----------------------------------------------------------------------
def _haar2(x):
    a = (x[0::2] + x[1::2]) / 2
    d = (x[0::2] - x[1::2]) / 2
    return [(a[:, 0::2] + a[:, 1::2]) / 2, (a[:, 0::2] - a[:, 1::2]) / 2,
            (d[:, 0::2] + d[:, 1::2]) / 2, (d[:, 0::2] - d[:, 1::2]) / 2]


def _ihaar2(LL, LH, HL, HH):
    a = np.empty((LL.shape[0], LL.shape[1] * 2)); d = np.empty_like(a)
    a[:, 0::2], a[:, 1::2] = LL + LH, LL - LH
    d[:, 0::2], d[:, 1::2] = HL + HH, HL - HH
    x = np.empty((a.shape[0] * 2, a.shape[1]))
    x[0::2], x[1::2] = a + d, a - d
    return x


def haar_denoise(gray, levels=2, k=3.0):
    """Haar DWT soft-threshold denoising (Sec. 7.10), universal-like threshold k*sigma."""
    H, W = gray.shape
    p = 2 ** levels
    x = np.pad(gray.astype(np.float64), ((0, (-H) % p), (0, (-W) % p)), mode='reflect')
    coeffs = []
    for _ in range(levels):
        LL, LH, HL, HH = _haar2(x)
        sig = np.median(np.abs(HH)) / 0.6745
        t = k * sig
        coeffs.append([np.sign(c) * np.maximum(np.abs(c) - t, 0) for c in (LH, HL, HH)])
        x = LL
    for LH, HL, HH in reversed(coeffs):
        x = _ihaar2(x, LH, HL, HH)
    return _finish(_u8(x[:H, :W]), sigma=1.0)


# ---- Ch9: morphology ---------------------------------------------------------------------
def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def tophat(gray, r=40):
    """White top-hat (Sec. 9.8) after CLAHE: removes the slowly varying soft-tissue background."""
    e = CLAHE.apply(gray)
    return cv2.GaussianBlur(cv2.morphologyEx(e, cv2.MORPH_TOPHAT, disk(r)).astype(np.float32), (0, 0), 2.0)


def open_close_by_reconstruction(gray, r=5):
    """Opening by reconstruction followed by closing by reconstruction (Sec. 9.6)."""
    e = CLAHE.apply(gray)
    marker = cv2.erode(e, disk(r))
    rec = _reconstruct_dilate(marker, e)
    m2 = cv2.dilate(rec, disk(r))
    rec2 = 255 - _reconstruct_dilate(255 - m2, 255 - rec)
    return cv2.GaussianBlur(rec2.astype(np.float32), (0, 0), 1.5)


def _reconstruct_dilate(marker, mask, it=200):
    k = np.ones((3, 3), np.uint8)
    prev = marker
    for _ in range(it):
        cur = np.minimum(cv2.dilate(prev, k), mask)
        if np.array_equal(cur, prev):
            break
        prev = cur
    return prev


def morph_gradient(smooth, r=2):
    s = smooth.astype(np.float32)
    return cv2.dilate(s, disk(r)) - cv2.erode(s, disk(r))


# ---- Ch10: edge maps ---------------------------------------------------------------------
def canny_map(smooth, lo=10, hi=30):
    e = cv2.Canny(_u8(smooth), lo, hi, L2gradient=True).astype(np.float32) / 255
    return cv2.GaussianBlur(e, (0, 0), 1.0)


def log_map(gray, sigma=3.0):
    """Marr-Hildreth: zero crossings of LoG, weighted by the local LoG slope (Sec. 10.2)."""
    g = cv2.GaussianBlur(CLAHE.apply(gray).astype(np.float32), (0, 0), sigma)
    L = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    zc = np.zeros_like(L)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        Ls = np.roll(np.roll(L, dy, 0), dx, 1)
        cross = (np.sign(L) != np.sign(Ls))
        zc = np.maximum(zc, cross * np.abs(L - Ls))
    return cv2.GaussianBlur(zc, (0, 0), 1.0)


def sobel_map(smooth):
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


# ---- Ch11: Fourier descriptors -----------------------------------------------------------
def fourier_smooth(pts, keep):
    """Keep the `keep` lowest-frequency Fourier descriptors of a closed contour (Sec. 11.3)."""
    z = pts[:, 0].astype(np.float64) + 1j * pts[:, 1]
    Z = np.fft.fft(z)
    n = len(z)
    f = np.fft.fftfreq(n) * n
    Z[np.abs(f) > keep] = 0
    zz = np.fft.ifft(Z)
    return np.stack([zz.real, zz.imag], 1).round().astype(np.int32)

"""Depth-controlled background blur with foreground-excluding normalized kernels.

This is a layered approximation, not a physical lens renderer or hidden-surface
reconstruction. RGB and positive metric depth only; no GT/semantic masks.
"""
from dataclasses import dataclass, asdict
import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    focus_margin_m: float = .15
    inverse_transition_per_m: float = .12
    maximum_sigma_px: float = 10.
    blur_levels: int = 5

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Finite renderer settings required')
        if (self.focus_margin_m < 0 or self.inverse_transition_per_m <= 0
                or self.maximum_sigma_px <= 0 or not isinstance(self.blur_levels, int)
                or isinstance(self.blur_levels, bool) or not 2 <= self.blur_levels <= 32):
            raise ValueError('Invalid blur settings')


def focus_from_roi(depth, xy, radius=5):
    """One reference RAW ROI establishes a shared focus distance, without GT."""
    z = np.asarray(depth)
    if z.ndim != 2 or not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError('Positive finite HxW reference depth required')
    x, y = xy
    if (not all(isinstance(v, (int, np.integer)) for v in (x, y, radius))
            or radius < 0 or x-radius < 0 or y-radius < 0
            or x+radius >= z.shape[1] or y+radius >= z.shape[0]):
        raise ValueError('Focus ROI must be wholly inside the image')
    return float(np.median(z[y-radius:y+radius+1, x-radius:x+radius+1]))


def srgb_to_linear(rgb):
    a = np.asarray(rgb, dtype=np.float32)/255
    return np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)


def linear_to_srgb(value):
    a = np.clip(value, 0, 1)
    return np.where(a <= .0031308, 12.92*a, 1.055*a**(1/2.4)-.055)


def blur_background(rgb, depth, focus_m, settings=Settings()):
    """Return uint8 image and float32 background alpha, with RAW/C shared settings.

    Pixels at/before focus+margin remain exactly sharp. Background alpha also
    weights blur sources, excluding sharp foreground colours from kernels.
    Per-pixel blur strength is interpolated between fixed Gaussian levels.
    """
    z = np.asarray(depth, dtype=np.float32)
    if (z.ndim != 2 or rgb.shape != (*z.shape, 3) or rgb.dtype != np.uint8
            or not np.isfinite(z).all() or (z <= 0).any()
            or not np.isfinite(focus_m) or focus_m <= 0):
        raise ValueError('Matching uint8 RGB, positive metric depth/focus required')
    far = focus_m+settings.focus_margin_m
    u = np.clip((1/far-1/z)/settings.inverse_transition_per_m, 0, 1)
    alpha = (u*u*(3-2*u)).astype(np.float32)
    linear = srgb_to_linear(rgb)
    coordinate = alpha*(settings.blur_levels-1)
    result = np.zeros_like(linear)
    for level in range(settings.blur_levels):
        weight = np.maximum(1-abs(coordinate-level), 0)
        if level == 0:
            blurred = linear
        else:
            sigma = settings.maximum_sigma_px*level/(settings.blur_levels-1)
            denominator = cv2.GaussianBlur(alpha, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
            numerator = cv2.GaussianBlur(linear*alpha[..., None], (0, 0), sigma,
                                         borderType=cv2.BORDER_REFLECT_101)
            blurred = np.where(denominator[..., None] > 1e-6,
                               numerator/np.maximum(denominator[..., None], 1e-6), linear)
        result += weight[..., None]*blurred
    composite = (1-alpha[..., None])*linear+alpha[..., None]*result
    out = np.rint(linear_to_srgb(composite)*255).astype(np.uint8)
    out[alpha == 0] = rgb[alpha == 0]
    return out, alpha

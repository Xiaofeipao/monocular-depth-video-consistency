"""Local two-plateau contrast compression; RGB assists location, never supplies depth.

Geometry is estimated from RAW. A blurred guide is used only for derivatives;
it does not initialize the output. No GT, other model, B scale or learned weights.
"""
from dataclasses import asdict, dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Parameters:
    gain: float = 1.6
    max_log_change: float = .04
    derivative_sigma: float = .8
    support_radius: int = 6
    minimum_depth_ratio: float = 1.03
    maximum_plateau_fraction: float = .25
    rgb_alignment_weight: float = .35
    maximum_alignment_px: float = 1.
    flat_denoise_weight: float = .10
    flat_log_range: float = .02

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Parameters must be finite')
        if not isinstance(self.support_radius, int) or isinstance(self.support_radius, bool) or self.support_radius < 3:
            raise ValueError('Integer support radius >=3 required')
        if (not 1 < self.gain <= 3 or not 0 < self.max_log_change <= .15
                or self.derivative_sigma <= 0 or self.minimum_depth_ratio <= 1
                or not 0 < self.maximum_plateau_fraction < .5
                or not 0 <= self.rgb_alignment_weight <= 1 or self.maximum_alignment_px < 0
                or not 0 <= self.flat_denoise_weight <= 1 or self.flat_log_range <= 0):
            raise ValueError('Invalid compression/support/bounds parameters')


def _inputs(depth, rgb):
    z = np.asarray(depth, dtype=np.float32)
    if z.ndim != 2 or rgb.shape != (*z.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected HxW positive depth and matching uint8 RGB')
    if not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError('Dense positive finite depth required; no hole filling')
    return z


def refine(depth, rgb, parameters=Parameters(), *, method='C_v2', return_diagnostics=False):
    """Preserve RAW away from supported transitions; return float32 metres.

    t in [0,1] describes position between two predicted log-depth plateaus.
    t**gain/(t**gain+(1-t)**gain) steepens a transition without moving its
    centre or inventing a new plateau. RGB can move its centre only slightly,
    with parallel gradient and colour-contrast support. All bounds use RAW.
    """
    if method not in ('C_v2', 'C_v2_no_sharpen', 'C_v2_no_RGB'):
        raise ValueError('Unknown v2 method')
    p = parameters
    z = _inputs(depth, rgb)
    raw = np.log(z.astype(np.float64))
    guide = cv2.GaussianBlur(raw, (0, 0), p.derivative_sigma, borderType=cv2.BORDER_REPLICATE)

    def sobel(a, dx, dy):
        return cv2.Sobel(a, cv2.CV_64F, dx, dy, ksize=3, borderType=cv2.BORDER_REPLICATE)/8

    gx, gy = sobel(guide, 1, 0), sobel(guide, 0, 1)
    norm = np.hypot(gx, gy)
    nx, ny = gx/np.maximum(norm, 1e-12), gy/np.maximum(norm, 1e-12)
    y, x = np.indices(z.shape, dtype=np.float32)

    def along(a, offset):
        return cv2.remap(a, np.ascontiguousarray(x+offset*nx, dtype=np.float32),
                         np.ascontiguousarray(y+offset*ny, dtype=np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    r = p.support_radius
    left_samples = np.stack([along(raw, -r-k) for k in (0, 2, 4)])
    right_samples = np.stack([along(raw, r+k) for k in (0, 2, 4)])
    left, right = np.median(left_samples, axis=0), np.median(right_samples, axis=0)
    contrast = right-left
    threshold = np.log(p.minimum_depth_ratio)
    depth_support = np.clip((contrast-threshold)/threshold, 0, 1)
    variation = np.maximum(np.ptp(left_samples, axis=0), np.ptp(right_samples, axis=0))
    plateau_support = np.clip(1-variation/(p.maximum_plateau_fraction*np.maximum(contrast, 1e-12)), 0, 1)
    t = (raw-left)/np.maximum(contrast, 1e-12)
    interior = np.clip(t/.1, 0, 1)*np.clip((1-t)/.1, 0, 1)
    gate = depth_support*plateau_support*interior*(norm > 1e-7)
    rim = r+4
    gate[:rim] = gate[-rim:] = 0
    gate[:, :rim] = gate[:, -rim:] = 0

    color = rgb.astype(np.float64)/255
    cx, cy = sobel(color, 1, 0), sobel(color, 0, 1)
    projection = np.sqrt(np.mean((cx*nx[..., None]+cy*ny[..., None])**2, axis=-1))
    energy = np.stack([along(projection, k) for k in (-2, -1, 0, 1, 2)])
    total = energy.sum(axis=0)
    rgb_center = sum(k*energy[i] for i, k in enumerate((-2, -1, 0, 1, 2)))/np.maximum(total, 1e-12)
    color_contrast = np.sqrt(np.mean((along(color, r)-along(color, -r))**2, axis=-1))
    rgb_confidence = np.clip(energy.max(axis=0)/.03, 0, 1)*np.clip(color_contrast/.1, 0, 1)
    depth_center = (.5-t)*contrast/np.maximum(norm, 1e-12)
    # RGB localization applies only while both centres are inside the local window.
    rgb_confidence *= np.clip(1-np.maximum(abs(depth_center)-2, 0)/2, 0, 1)
    shift = np.clip(rgb_center-depth_center, -p.maximum_alignment_px, p.maximum_alignment_px)
    shift *= p.rgb_alignment_weight*rgb_confidence
    if method == 'C_v2_no_RGB':
        shift = np.zeros_like(shift)
    localized = np.clip(t-shift*norm/np.maximum(contrast, 1e-12), 0, 1)
    gain = 1. if method == 'C_v2_no_sharpen' else p.gain
    a, b = localized**gain, (1-localized)**gain
    compressed = a/np.maximum(a+b, 1e-12)
    target = left+contrast*compressed

    kernel = np.ones((2*r+1, 2*r+1), dtype=np.uint8)
    lower, upper = cv2.erode(raw, kernel), cv2.dilate(raw, kernel)
    # Denoise only low-range areas; exclude a neighbourhood of detected gradients.
    near_edge = cv2.dilate((norm > .005).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    flat_weight = p.flat_denoise_weight*np.clip(1-(upper-lower)/p.flat_log_range, 0, 1)
    flat_weight[near_edge] = 0
    seed = raw+flat_weight*(cv2.GaussianBlur(raw, (0, 0), .6, borderType=cv2.BORDER_REPLICATE)-raw)
    unbounded = seed+gate*(target-raw)
    lo, hi = np.maximum(lower, raw-p.max_log_change), np.minimum(upper, raw+p.max_log_change)
    value = np.clip(unbounded, lo, hi)
    output = np.exp(value).astype(np.float32)
    if not np.isfinite(output).all() or (output <= 0).any():
        raise FloatingPointError('Invalid v2 output')
    if return_diagnostics:
        return output, dict(depth_support=depth_support.astype(np.float32),
            plateau_support=plateau_support.astype(np.float32), gate=gate.astype(np.float32),
            rgb_confidence=rgb_confidence.astype(np.float32), rgb_shift_px=shift.astype(np.float32),
            flat_weight=flat_weight.astype(np.float32), log_change=(value-raw).astype(np.float32),
            bound_active=(abs(value-unbounded) > 1e-10).astype(np.float32))
    return output

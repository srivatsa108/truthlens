"""Upgraded content-forensic descriptors from cached (T, H, W, 3) RGB frames.

Addresses gaps identified in the baseline tabular extractors:
- True Sobel gradient magnitude (instead of mixed 2nd derivative dx=1, dy=1).
- 2-D FFT periodic peakiness and H/V orientation anisotropy.
- Chroma-channel (Cb/Cr) FFT energy and temporal flicker.
- Horizontal + vertical residual autocorrelation and cross-channel R/G/B correlation.
- 4x4 spatial tile inconsistency (center vs background sharpness/noise variation).
- Temporal frame diff and temporal high-pass residual difference.

No filenames, paths, or container metadata are ever read here.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import stats

from truthlens.cnn.frames import FrameStack

FORENSIC_NAMES: tuple[str, ...] = (
    # Frequency & periodic artifacts
    "fft_hf_ratio",
    "fft_mid_ratio",
    "fft_radial_slope",
    "fft_peak_ratio",
    "fft_hv_anisotropy",
    "chroma_fft_hf",
    # Noise, sharpness, demosaicing residuals
    "lap_logvar_mean",
    "lap_logvar_std",
    "sobel_mag_mean",
    "sobel_mag_p99",
    "resid_std",
    "resid_kurtosis",
    "resid_ac_h",
    "resid_ac_v",
    "resid_corr_rg",
    "resid_corr_gb",
    # Local / patch inconsistency (4x4 grid)
    "tile_lap_cv",
    "tile_resid_cv",
    # Color & dynamic range
    "sat_mean",
    "sat_std",
    "val_std",
    "colorfulness",
    "clipped_share",
    # Temporal stability across sampled frames
    "temp_diff_mean",
    "temp_diff_cv",
    "temp_resid_diff",
    "temp_lum_flicker",
    "temp_chroma_flicker",
)


def _safe_corr(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    sa = float(a.std())
    sb = float(b.std())
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    c = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return c if np.isfinite(c) else 0.0


def _tile_cv(arr: NDArray[np.float32], grid: int = 4) -> float:
    h, w = arr.shape
    th, tw = h // grid, w // grid
    if th < 4 or tw < 4:
        return 0.0
    vals: list[float] = []
    for r in range(grid):
        for c in range(grid):
            patch = arr[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
            vals.append(float(patch.std()))
    mu = float(np.mean(vals))
    return float(np.std(vals) / (mu + 1e-6))


def _fft_stats(
    g: NDArray[np.float32],
    win: NDArray[np.float32],
    r_grid: NDArray[np.float32],
    bins: NDArray[np.float64],
    angle_h: NDArray[np.bool_],
    angle_v: NDArray[np.bool_],
) -> tuple[float, float, float, float, float]:
    gc = g - float(g.mean())
    power = (np.abs(np.fft.fftshift(np.fft.fft2(gc * win))) ** 2).astype(np.float64)
    total = float(power.sum()) + 1e-9
    hf = float(power[r_grid > 0.35].sum() / total)
    mid = float(power[(r_grid > 0.15) & (r_grid <= 0.35)].sum() / total)

    idx = np.digitize(r_grid.ravel(), bins)
    sums = np.bincount(idx, weights=power.ravel(), minlength=len(bins) + 1)
    cnts = np.bincount(idx, minlength=len(bins) + 1)
    prof = sums[1:-1] / np.maximum(cnts[1:-1], 1)
    ok = prof > 0
    slope = (
        float(np.polyfit(np.log(bins[:-1][ok]), np.log(prof[ok]), 1)[0])
        if int(ok.sum()) > 4
        else 0.0
    )

    # Periodic peakiness in the mid/high band (checkerboard / upsampling peaks)
    band = power[(r_grid > 0.20) & (r_grid < 0.85)]
    if band.size > 16:
        med = float(np.median(band)) + 1e-12
        peak_ratio = float(np.log1p(np.percentile(band, 99.9) / med))
    else:
        peak_ratio = 0.0

    eh = float(power[angle_h].sum())
    ev = float(power[angle_v].sum())
    aniso = float((eh - ev) / (eh + ev + 1e-9))
    return hf, mid, slope, peak_ratio, aniso


def extract_forensic_vector(frames: FrameStack) -> NDArray[np.float32]:
    """Compute a 28-dim content-forensic feature vector from (T, H, W, 3) uint8 RGB."""
    t, h, w, _ = frames.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    yy, xx = np.indices((h, w))
    dy = (yy - h / 2.0) / (h / 2.0)
    dx = (xx - w / 2.0) / (w / 2.0)
    r_grid = np.hypot(dy, dx).astype(np.float32)
    bins = np.linspace(0.02, 1.0, 20)
    ang = np.abs(np.arctan2(dy, dx))
    ring = (r_grid > 0.15) & (r_grid < 0.85)
    angle_h = ring & ((ang < np.pi / 8) | (ang > 7 * np.pi / 8))
    angle_v = ring & (np.abs(ang - np.pi / 2) < np.pi / 8)

    fft_hf, fft_mid, fft_slope, fft_peak, fft_aniso, c_fft_hf = ([] for _ in range(6))
    lap_lv, sob_m, sob_p99 = [], [], []
    res_std, res_kurt, res_ach, res_acv, corr_rg, corr_gb = ([] for _ in range(6))
    tile_lap, tile_res = [], []
    sat_m, sat_s, val_s, colorful, clip_s = ([] for _ in range(5))

    grays: list[NDArray[np.float32]] = []
    resids: list[NDArray[np.float32]] = []
    cb_means: list[float] = []
    cr_means: list[float] = []
    lum_means: list[float] = []

    for i in range(t):
        rgb = frames[i]
        rgb_f = rgb.astype(np.float32)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        grays.append(g)
        lum_means.append(float(g.mean()))
        cr_means.append(float(ycrcb[..., 1].mean()))
        cb_means.append(float(ycrcb[..., 2].mean()))

        hf, mid, sl, pk, an = _fft_stats(g, win, r_grid, bins, angle_h, angle_v)
        fft_hf.append(hf)
        fft_mid.append(mid)
        fft_slope.append(sl)
        fft_peak.append(pk)
        fft_aniso.append(an)

        # Chroma high-frequency energy (Cb & Cr averaged)
        cb_c = ycrcb[..., 2] - float(ycrcb[..., 2].mean())
        cr_c = ycrcb[..., 1] - float(ycrcb[..., 1].mean())
        pcb = np.abs(np.fft.fftshift(np.fft.fft2(cb_c * win))) ** 2
        pcr = np.abs(np.fft.fftshift(np.fft.fft2(cr_c * win))) ** 2
        c_fft_hf.append(
            0.5
            * (
                float(pcb[r_grid > 0.35].sum() / (pcb.sum() + 1e-9))
                + float(pcr[r_grid > 0.35].sum() / (pcr.sum() + 1e-9))
            )
        )

        # Sharpness and true Sobel gradient magnitude
        lap = cv2.Laplacian(g, cv2.CV_32F)
        lap_lv.append(float(np.log(float(lap.var()) + 1e-6)))
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        sob_m.append(float(gmag.mean()))
        sob_p99.append(float(np.percentile(gmag, 99)))

        # High-pass noise residuals (luminance + RGB cross-channel)
        blur_g = cv2.GaussianBlur(g, (0, 0), 1.2)
        resid = g - blur_g
        resids.append(resid)
        res_std.append(float(resid.std()))
        kval = float(stats.kurtosis(resid.ravel()))
        res_kurt.append(kval if np.isfinite(kval) else 0.0)
        res_ach.append(_safe_corr(resid[:, :-1], resid[:, 1:]))
        res_acv.append(_safe_corr(resid[:-1, :], resid[1:, :]))

        blur_rgb = cv2.GaussianBlur(rgb_f, (0, 0), 1.2)
        res_rgb = rgb_f - blur_rgb
        corr_rg.append(_safe_corr(res_rgb[..., 0], res_rgb[..., 1]))
        corr_gb.append(_safe_corr(res_rgb[..., 1], res_rgb[..., 2]))

        tile_lap.append(_tile_cv(lap, grid=4))
        tile_res.append(_tile_cv(resid, grid=4))

        sat_m.append(float(hsv[..., 1].mean()))
        sat_s.append(float(hsv[..., 1].std()))
        val_s.append(float(hsv[..., 2].std()))
        r, gr, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
        rg, yb = r - gr, 0.5 * (r + gr) - b
        colorful.append(
            float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
        )
        clip_s.append(float(((g <= 3) | (g >= 252)).mean()))

    # Temporal cues across evenly spaced frames
    td = [float(np.abs(grays[i + 1] - grays[i]).mean()) for i in range(t - 1)]
    trd = [float(np.abs(resids[i + 1] - resids[i]).mean()) for i in range(t - 1)]
    td_mean = float(np.mean(td)) if td else 0.0
    td_cv = float(np.std(td) / (td_mean + 1e-6)) if td else 0.0
    chroma_fl = 0.5 * (float(np.std(cb_means)) + float(np.std(cr_means)))

    vec = np.array(
        [
            float(np.mean(fft_hf)),
            float(np.mean(fft_mid)),
            float(np.mean(fft_slope)),
            float(np.mean(fft_peak)),
            float(np.mean(fft_aniso)),
            float(np.mean(c_fft_hf)),
            float(np.mean(lap_lv)),
            float(np.std(lap_lv)),
            float(np.mean(sob_m)),
            float(np.mean(sob_p99)),
            float(np.mean(res_std)),
            float(np.mean(res_kurt)),
            float(np.mean(res_ach)),
            float(np.mean(res_acv)),
            float(np.mean(corr_rg)),
            float(np.mean(corr_gb)),
            float(np.mean(tile_lap)),
            float(np.mean(tile_res)),
            float(np.mean(sat_m)),
            float(np.mean(sat_s)),
            float(np.mean(val_s)),
            float(np.mean(colorful)),
            float(np.mean(clip_s)),
            td_mean,
            td_cv,
            float(np.mean(trd)) if trd else 0.0,
            float(np.std(lum_means)),
            chroma_fl,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

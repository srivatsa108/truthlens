"""One table from feature name to plain English. Nothing else writes evidence text."""

from __future__ import annotations

# feature -> (noun phrase, meaning if high, meaning if low)
FEATURE_TEXT: dict[str, tuple[str, str, str]] = {
    "temporal.diff_mean": (
        "frame-to-frame change",
        "a lot of motion between frames",
        "very little change between frames",
    ),
    "temporal.diff_cv": (
        "irregularity of frame-to-frame change",
        "motion that speeds up and stalls",
        "unusually steady motion",
    ),
    "temporal.flow_mag_mean": (
        "average optical-flow speed",
        "fast apparent motion",
        "slow apparent motion",
    ),
    "temporal.flow_mag_std": (
        "variation in motion speed",
        "uneven motion speed",
        "unnaturally even motion speed",
    ),
    "temporal.flow_spatial_grad": (
        "local motion roughness",
        "neighbouring pixels moving differently",
        "very smooth motion field",
    ),
    "temporal.flow_dir_coherence": (
        "direction coherence of motion",
        "everything moving the same way",
        "motion going in many directions",
    ),
    "temporal.lum_flicker": (
        "brightness flicker",
        "brightness that wobbles over time",
        "very stable brightness",
    ),
    "temporal.lum_jump": (
        "frame-to-frame brightness jumps",
        "abrupt brightness changes",
        "very smooth brightness",
    ),
    "frequency.fft_hf_ratio": (
        "high-frequency energy share",
        "plenty of fine detail",
        "little fine detail",
    ),
    "frequency.fft_hf_ratio_std": (
        "variation of high-frequency energy",
        "uneven fine detail across frames",
        "uniform fine detail across frames",
    ),
    "frequency.fft_mid_ratio": (
        "mid-frequency energy share",
        "strong mid-scale texture",
        "weak mid-scale texture",
    ),
    "frequency.radial_slope": (
        "spectrum slope",
        "a flatter spectrum",
        "a steeper spectrum (smoother image)",
    ),
    "frequency.radial_slope_std": (
        "variation of spectrum slope",
        "an unstable spectrum",
        "a very stable spectrum",
    ),
    "frequency.dct_hf_ratio": (
        "high-band DCT energy",
        "much energy in fine detail",
        "little energy in fine detail",
    ),
    "noise.lap_logvar": ("sharpness", "a very sharp image", "a soft, smooth image"),
    "noise.lap_logvar_std": (
        "variation of sharpness across frames",
        "sharpness that changes a lot",
        "constant sharpness",
    ),
    "noise.resid_std": (
        "noise level",
        "visible sensor-like noise",
        "very little noise",
    ),
    "noise.resid_kurtosis": (
        "peakedness of the noise",
        "spiky, heavy-tailed noise",
        "flat, even noise",
    ),
    "noise.resid_autocorr": (
        "correlation of neighbouring noise",
        "noise that is spatially structured",
        "noise that is nearly independent",
    ),
    "noise.lbp_entropy": (
        "micro-texture variety",
        "a wide variety of micro-textures",
        "repetitive micro-textures",
    ),
    "noise.lbp_uniform_share": (
        "share of simple micro-patterns",
        "mostly simple edges and flats",
        "many irregular micro-patterns",
    ),
    "noise.edge_p99": (
        "strength of the strongest edges",
        "very crisp edges",
        "soft edges",
    ),
    "color.sat_mean": ("average colour saturation", "vivid colours", "muted colours"),
    "color.sat_std": (
        "spread of saturation",
        "very mixed saturation",
        "uniform saturation",
    ),
    "color.val_std": (
        "spread of brightness",
        "a wide tonal range",
        "a narrow tonal range",
    ),
    "color.colorfulness": ("colourfulness", "a very colourful image", "a dull image"),
    "color.hist_entropy": (
        "colour histogram richness",
        "a rich colour distribution",
        "a sparse colour distribution",
    ),
    "color.clipped_share": (
        "share of clipped pixels",
        "many blown-out or crushed pixels",
        "almost no clipped pixels",
    ),
    "color.brightness_drift": (
        "brightness drift across the clip",
        "brightness changing across the clip",
        "constant brightness across the clip",
    ),
    "compression.blockiness": (
        "block-edge strength",
        "visible 8x8 block edges",
        "no visible block edges",
    ),
    "compression.dct_zero_share": (
        "share of empty DCT coefficients",
        "heavily quantised content",
        "lightly quantised content",
    ),
    "compression.dc_to_ac_ratio": (
        "flatness of 8x8 blocks",
        "mostly flat blocks",
        "blocks full of detail",
    ),
    "metadata.log_bitrate": ("bitrate", "a high bitrate", "a low bitrate"),
    "metadata.log_size": ("file size", "a large file", "a small file"),
    "metadata.fps": ("frame rate", "a high frame rate", "a low frame rate"),
    "metadata.duration_s": ("duration", "a long clip", "a short clip"),
    "metadata.width": ("width", "a wide frame", "a narrow frame"),
    "metadata.height": ("height", "a tall frame", "a short frame"),
}


def phrase(feature: str) -> tuple[str, str, str]:
    if feature in FEATURE_TEXT:
        return FEATURE_TEXT[feature]
    fam, _, name = feature.partition(".")
    label = f"{fam} {name.replace('_', ' ')}"
    return label, "a high value", "a low value"


def level_word(pct: float) -> str:
    if pct >= 90:
        return "unusually high"
    if pct >= 65:
        return "high"
    if pct > 35:
        return "typical"
    if pct > 10:
        return "low"
    return "unusually low"


def evidence_sentence(
    feature: str, value: float, pct_real: float, pct_fake: float, towards: str
) -> str:
    label, high_m, low_m = phrase(feature)
    word = level_word(pct_real)
    meaning = high_m if pct_real >= 50 else low_m
    cap = label[0].upper() + label[1:]
    return (
        f"{cap} is {word} for a real video ({pct_real:.0f}th percentile of real, "
        f"{pct_fake:.0f}th of AI training videos): {meaning}. "
        f"This pushed the score towards {towards}."
    )

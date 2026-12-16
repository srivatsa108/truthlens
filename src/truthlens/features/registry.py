"""Extractor registry (Open/Closed): add a class, register it, nothing else changes."""

from __future__ import annotations

from collections.abc import Callable

from truthlens.domain.interfaces import FeatureExtractor
from truthlens.errors import ConfigError
from truthlens.features.color import ColorExtractor
from truthlens.features.compression import CompressionExtractor
from truthlens.features.frequency import FrequencyExtractor
from truthlens.features.metadata import MetadataExtractor
from truthlens.features.noise import NoiseExtractor
from truthlens.features.temporal import TemporalExtractor

_REGISTRY: dict[str, Callable[[], FeatureExtractor]] = {}


def register(name: str, factory: Callable[[], FeatureExtractor]) -> None:
    _REGISTRY[name] = factory


def available() -> list[str]:
    return sorted(_REGISTRY)


def build(names: list[str], use_metadata: bool = False) -> list[FeatureExtractor]:
    wanted = list(names) + (["metadata"] if use_metadata else [])
    out: list[FeatureExtractor] = []
    for n in wanted:
        if n not in _REGISTRY:
            raise ConfigError(f"Unknown feature family {n!r}.")
        out.append(_REGISTRY[n]())
    return out


for _cls in (
    TemporalExtractor,
    FrequencyExtractor,
    NoiseExtractor,
    ColorExtractor,
    CompressionExtractor,
    MetadataExtractor,
):
    register(_cls.name, _cls)

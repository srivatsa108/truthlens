"""One extraction pipeline reused by the API, the worker and every job."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from truthlens.config import AppConfig
from truthlens.domain.interfaces import FeatureExtractor
from truthlens.domain.models import FeatureVector, SampledVideo, VideoMeta
from truthlens.ingest.preprocess import Preprocessor
from truthlens.ingest.probe import check_caps, probe
from truthlens.ingest.sampler import WindowSampler


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extractor_key(ex: FeatureExtractor, cfg: AppConfig) -> str:
    """Cache key part: name, version, own params and every sampler/preprocess param."""
    blob = json.dumps(
        {"v": ex.version, "p": ex.params(), "ing": cfg.ingest.model_dump()},
        sort_keys=True,
    )
    return f"{ex.name}-{ex.version}-{hashlib.sha256(blob.encode()).hexdigest()[:10]}"


class FeaturePipeline:
    def __init__(
        self,
        cfg: AppConfig,
        extractors: list[FeatureExtractor],
        cache_dir: Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._extractors = extractors
        self._cache_dir = cache_dir
        self._sampler = WindowSampler(cfg.ingest)
        self._pre = Preprocessor(cfg.ingest)

    @property
    def extractors(self) -> list[FeatureExtractor]:
        return self._extractors

    def prepare(self, path: Path, enforce_caps: bool = True) -> SampledVideo:
        """Probe, check caps, sample and preprocess one video."""
        meta: VideoMeta = probe(path, self._cfg.limits.ffprobe_timeout_s)
        if enforce_caps:
            check_caps(meta, self._cfg)
        raw = self._sampler.sample(path, meta.n_frames)
        out = self._pre.apply(raw)
        return SampledVideo(out.spatial, out.windows, meta)

    def _cache_file(self, digest: str, key: str) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / digest[:2] / digest / f"{key}.json"

    def run(self, path: Path, enforce_caps: bool = True) -> FeatureVector:
        digest = file_sha256(path) if self._cache_dir else ""
        values: dict[str, float] = {}
        missing: list[FeatureExtractor] = []
        for ex in self._extractors:
            cf = self._cache_file(digest, extractor_key(ex, self._cfg))
            if cf is not None and cf.exists():
                values.update(json.loads(cf.read_text()))
            else:
                missing.append(ex)
        if missing:
            video = self.prepare(path, enforce_caps)
            for ex in missing:
                feats = {
                    f"{ex.name}.{k}": float(v) for k, v in ex.extract(video).items()
                }
                values.update(feats)
                cf = self._cache_file(digest, extractor_key(ex, self._cfg))
                if cf is not None:
                    cf.parent.mkdir(parents=True, exist_ok=True)
                    cf.write_text(json.dumps(feats))
        return FeatureVector(values)

    def run_on_video(self, video: SampledVideo) -> FeatureVector:
        """No cache: used for perturbed copies in the stability check."""
        values: dict[str, float] = {}
        for ex in self._extractors:
            values.update(
                {f"{ex.name}.{k}": float(v) for k, v in ex.extract(video).items()}
            )
        return FeatureVector(values)

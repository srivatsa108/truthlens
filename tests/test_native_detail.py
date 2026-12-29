import subprocess
from pathlib import Path

import numpy as np

from truthlens.cnnrnn.data import SIZE, _decode


def test_native_decode_keeps_fine_detail(tmp_path: Path) -> None:
    """2-pixel stripes in a 640 px video survive a native crop, not a 4x shrink."""
    video = tmp_path / "stripes.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=black:size=640x640:rate=8:duration=1,"
         "geq=lum='255*lt(mod(X,4),2)':cb=128:cr=128",
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(video)],
        check=True, capture_output=True,
    )  # fmt: skip

    def contrast(native: bool) -> float:
        frames = _decode(video, tmp_path / "s.mp4", 1, native=native)
        assert frames.shape[1:] == (SIZE, SIZE, 3)
        return float(np.abs(np.diff(frames[0, :, :, 0].astype(int), axis=1)).mean())

    assert contrast(native=True) > 60
    assert contrast(native=False) < 20

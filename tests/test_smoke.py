import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from fdlp import generate_env_feats


def test_fdlp_smoke_on_synthetic_audio() -> None:
    sample_rate = 8000
    time = np.arange(sample_rate // 2, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(42)
    audio = np.sin(2 * np.pi * 440 * time) + 0.01 * rng.standard_normal(time.shape)

    features = generate_env_feats(
        (audio[np.newaxis, :] * (2**15)).astype(np.float64),
        sr=sample_rate,
    )

    assert features.shape[0] == 36
    assert features.shape[1] > 0
    assert np.isfinite(features).all()


def test_import_has_no_filesystem_or_output_side_effects(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    result = subprocess.run(
        [sys.executable, "-c", "import fdlp"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout == ""
    assert result.stderr == ""
    assert list(tmp_path.iterdir()) == []

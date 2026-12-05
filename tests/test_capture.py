"""Photo capture helpers and the synthetic team (no camera needed)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from eigenfaces import config
from eigenfaces.camera import FrameSource
from eigenfaces.capture import next_index, safe_name

ROOT = Path(__file__).resolve().parents[1]


def test_safe_name_and_numbering(tmp_path):
    assert safe_name("Ozan Yiğit") == "ozan_yigit"
    with pytest.raises(ValueError):
        safe_name("  ")
    (tmp_path / "x_007.jpg").touch()
    assert next_index(tmp_path) == 8


def test_videos_are_mirrored_like_the_camera(tmp_path):
    video = tmp_path / "ramp.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1))
    writer.write(cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR))      # dark left, bright right
    writer.release()
    mirrored = FrameSource(video=video).read()
    as_recorded = FrameSource(video=video, mirror=False).read()
    assert mirrored[:, :8].mean() > 200 and as_recorded[:, :8].mean() < 50


@pytest.mark.skipif(not (config.ATT_DIR / "s1" / "1.pgm").exists(), reason="AT&T data missing")
def test_synthetic_session_is_a_team_with_roles(tmp_path):
    (tmp_path / "data").mkdir()
    for name, target in [("data/att_faces", config.ATT_DIR), ("models", config.MODELS_DIR)]:
        shutil.copytree(target, tmp_path / name)            # copies work on every OS
    env = {**os.environ, "EIGENFACES_ROOT": str(tmp_path)}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_session.py"),
                    str(tmp_path)], check=True, env=env)
    assert (tmp_path / "session.avi").stat().st_size > 0
    check = ("from eigenfaces import config, data; "
             "print(data.read_roles(config.TEAM_DIR)); "
             "print({n: len(c) for n, c in data.load_team(config.TEAM_DIR).items()})")
    out = subprocess.run([sys.executable, "-c", check], check=True, env=env,
                         capture_output=True, text=True).stdout
    assert "'enrolled': ['alice', 'bob'], 'unknown': ['carol']" in out
    assert "'alice': 10, 'bob': 10, 'carol': 10" in out

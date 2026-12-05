"""End-to-end test of the live demo without a camera (synthetic video from AT&T faces)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eigenfaces import config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (config.ATT_DIR / "s1" / "1.pgm").exists(), reason="AT&T data missing")
def test_demo_runs_headless_on_a_video(tmp_path):
    (tmp_path / "data").mkdir()
    for name, target in [("data/att_faces", config.ATT_DIR), ("models", config.MODELS_DIR)]:
        shutil.copytree(target, tmp_path / name)            # copies work on every OS
    env = {**os.environ, "EIGENFACES_ROOT": str(tmp_path)}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_session.py"),
                    str(tmp_path)], check=True, env=env)
    assert json.loads((tmp_path / "data/team/roles.json").read_text())["unknown"] == ["carol"]
    out = subprocess.run([sys.executable, "-m", "eigenfaces.demo", "--from-photos", "--video",
                          str(tmp_path / "session.avi"), "--headless", "--max-frames", "90"],
                         check=True, env=env, capture_output=True, text=True).stdout
    assert "enrolled alice" in out and "enrolled bob" in out
    labels = [line.split()[2] for line in out.splitlines() if line.startswith("frame")]
    assert len(labels) == 90                    # the video shows alice, bob, carol, 30 frames each
    for expected, segment in (("alice", labels[:30]), ("bob", labels[30:60]),
                              ("Unknown", labels[60:])):
        assert segment.count(expected) >= 20, (expected, segment)

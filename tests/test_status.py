"""Exercise the status boundary using only synthetic local IPC state."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from deepfake.cli import main
from deepfake.ipc import SessionBus, process_instance, read_json, state_dir, write_json_atomic
from deepfake.status import session_status


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    for name in ("HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))


def test_status_on_clean_home_creates_nothing(tmp_path):
    result = CliRunner().invoke(main, ["status", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["state"] == "idle"
    assert not list(tmp_path.iterdir())


def test_status_indexes_only_backend_counts_and_redacts():
    bus = SessionBus("private-session-token")
    try:
        bus.update(
            state="running", mode="webcam", consent_notice_acknowledged=True, watermark_enabled=True,
            keyframes=4, generated_frames=9, frames=888, pending_face="private-reference",
            output_video="/private/output.mp4", source_face_path="/private/source.png",
        )
        result = CliRunner().invoke(main, ["status", "--json"])
        assert result.exit_code == 0
        assert "private" not in result.output
        assert json.loads(result.output) == {
            "schema": 1, "state": "running", "mode": "webcam", "notice_acknowledged": True,
            "watermark": "enabled", "native_frames": 4, "interpolated_frames": 9,
        }
        bus.update(keyframes=None, generated_frames=False, watermark_enabled=False)
        status = session_status()
        assert status["native_frames"] is None and status["interpolated_frames"] is None
        assert status["watermark"] == "disabled"
    finally:
        bus.close()
    assert session_status()["state"] == "stopped"


@pytest.mark.parametrize("change", [
    {"ts": 0},
    {"ts": float("nan")},
    {"ts": time.time() + 1000},
    {"process_instance": "stale-process"},
    {"protocol_version": True},
])
def test_invalid_or_stale_live_status_is_unavailable(change):
    bus = SessionBus("fixture")
    try:
        bus.update(state="running")
        path = state_dir() / "session.json"
        raw = read_json(path)
        assert raw["process_instance"] == process_instance(os.getpid())
        write_json_atomic(path, {**raw, **change})
        assert session_status()["state"] == "unavailable"
    finally:
        bus.close()


def test_dead_subprocess_cannot_show_as_running():
    program = (
        "from deepfake.ipc import SessionBus\n"
        "from time import sleep\n"
        "bus = SessionBus('disposable-fixture')\n"
        "bus.update(state='running')\n"
        "print('ready', flush=True)\n"
        "sleep(30)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    with subprocess.Popen(
        [sys.executable, "-c", program], env=env, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            assert proc.stdout.readline() == "ready\n"
            assert session_status()["state"] == "running"
        finally:
            proc.kill()
            proc.wait(timeout=5)
    assert session_status()["state"] == "unavailable"

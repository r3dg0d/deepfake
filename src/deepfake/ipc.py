"""Local IPC for Deepfake sessions (JSON state + control files).

No network server. The runtime publishes structured session state under
``~/.local/state/deepfake/`` for scripts and status tools to read. Control
commands (for example ``stop``) land in ``control.json`` and are drained by
the session.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

STATE_DIR_NAME = "deepfake"
PROTOCOL_VERSION = 1


def state_dir(*, create: bool = True) -> Path:
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base) if base else Path.home() / ".local" / "state"
    d = root / STATE_DIR_NAME
    if create:
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o700)
    return d


def session_path() -> Path:
    return state_dir() / "session.json"


def preview_json_path() -> Path:
    return state_dir() / "preview.json"


def control_path() -> Path:
    return state_dir() / "control.json"


def pid_path() -> Path:
    return state_dir() / "session.pid"


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError):
        return {}


def process_instance(pid: int) -> str | None:
    """Linux boot and process start identity; zombies cannot own a live session."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        # comm may contain spaces or parentheses. Fields after its last ")" start at 3.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in {"Z", "X", "x"}:
            return None
        return f"{boot}:{int(fields[19])}"
    except (OSError, ValueError, IndexError):
        return None


class SessionBus:
    """Publishes live session state and drains control commands."""

    def __init__(self, session_id: str) -> None:
        self._lock = (state_dir() / "session.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            self._lock.close()
            raise RuntimeError("Another Deepfake session is active. Stop it before starting or switching engines.") from e
        self.session_id = session_id
        self._state: dict[str, Any] = {
            "session_id": session_id,
            "protocol_version": PROTOCOL_VERSION,
            "active": False,
            "mode": None,
            "state": "init",
            "pid": os.getpid(),
            "process_instance": process_instance(os.getpid()),
            "ts": time.time(),
        }
        write_json_atomic(session_path(), self._state)
        pid_path().write_text(f"{os.getpid()}\n{session_id}\n", encoding="utf-8")

    def update(self, **fields: Any) -> None:
        self._state.update(fields)
        self._state["ts"] = time.time()
        self._state["active"] = self._state.get("state") in (
            "running",
            "starting",
            "paused",
            "processing",
        )
        write_json_atomic(session_path(), self._state)
        # Keep preview.json in sync for older overlay shells.
        preview = {
            "active": bool(self._state.get("active")),
            "fps": self._state.get("output_fps") or self._state.get("alphaface_fps") or 0,
            "frames": self._state.get("frames") or 0,
            "width": self._state.get("width") or 0,
            "height": self._state.get("height") or 0,
            "uptime_s": self._state.get("uptime_s") or 0,
            "title": "deepfake",
            "ts": self._state["ts"],
            "session": self._state,
        }
        write_json_atomic(preview_json_path(), preview)

    def snapshot(self) -> dict[str, Any]:
        return dict(self._state)

    def drain_controls(self) -> list[dict[str, Any]]:
        commands = []
        inbox = state_dir() / "controls"
        if inbox.is_dir():
            for p in sorted(inbox.glob("*.json"))[:100]:
                data = read_json(p)
                p.unlink(missing_ok=True)
                if self._valid_control(data):
                    commands.append(data)
        commands.extend(c for c in self._drain_legacy() if self._valid_control(c))
        return commands

    def _valid_control(self, data) -> bool:
        return (isinstance(data, dict) and data.get("session_id", self.session_id) == self.session_id
                and data.get("protocol_version", PROTOCOL_VERSION) == PROTOCOL_VERSION
                and data.get("cmd") in {"stop", "quit", "exit", "set_face", "set_frame_gen"})

    def _drain_legacy(self) -> list[dict[str, Any]]:
        path = control_path()
        if not path.is_file():
            return []
        data = read_json(path)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        if not data:
            return []
        if isinstance(data, list):
            return [c for c in data if isinstance(c, dict)]
        if isinstance(data, dict) and "cmd" in data:
            return [data]
        if isinstance(data, dict) and "commands" in data:
            return [c for c in data["commands"] if isinstance(c, dict)]
        return []

    def close(self, *, state: str = "stopped") -> None:
        if self._lock.closed:
            return
        self.update(state=state, active=False)
        try:
            if pid_path().is_file():
                pid_path().unlink()
        except OSError:
            pass
        fcntl.flock(self._lock, fcntl.LOCK_UN)
        self._lock.close()


def send_control(session_id: str, cmd: str) -> None:
    import uuid

    if cmd != "stop":
        raise ValueError("Only stop is supported by the desktop session controller")
    inbox = state_dir() / "controls"
    inbox.mkdir(mode=0o700, exist_ok=True)
    write_json_atomic(inbox / f"{time.time_ns()}-{uuid.uuid4().hex}.json", {
        "protocol_version": PROTOCOL_VERSION, "session_id": session_id, "cmd": cmd,
    })

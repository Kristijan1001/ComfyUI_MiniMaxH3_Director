"""Auto-recover after a crash (Director "auto_recover" toggle).

Long Director runs can die in ways that only a ComfyUI restart fixes: a CUDA
illegal memory access poisons the GPU context for the rest of the process, and
dynamic-VRAM (aimdo) host-buffer failures can kill ComfyUI's worker thread so
nothing runs any more. Re-queueing the same job with the same seed resumes it:
finished segments still match their cache and load from disk, so the run goes on
from the failed segment.

How it works:

- Journal: when a run starts with auto_recover on, the queued job (graph, extra
  data, output targets) is written to ``output/minimax_seg_cache/_recovery/``.
  It is deleted when the run finishes, when it is cancelled / interrupted, and
  after an ordinary error (a settings mistake would only fail again).
- Detection: a GPU / memory error inside the run, or no progress at all for
  STALL_MINUTES while a run is active (dead worker thread, hang). Either one
  marks the journal and restarts ComfyUI the same way the Manager's Restart does.
- Resume: when ComfyUI starts, journals of runs that did not finish are queued
  again (same seed). At most MAX_ATTEMPTS times per run, so an error that comes
  back every time cannot loop forever.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.request

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director.recovery")

MAX_ATTEMPTS = 3
STALL_MINUTES = 30
RESUME_DELAY_S = 20
FATAL_MARKERS = (
    "illegal memory access",
    "cublas_status",
    "cudnn_status",
    "cuda error",
    "device-side assert",
    "aimdo",
    "hostbuf",
    "hostbuffer",
    "out of memory",
)

_lock = threading.Lock()
_active: dict | None = None  # {"path", "since", "beat"}
_threads_started = False


def _dir() -> str | None:
    try:
        import folder_paths

        d = os.path.join(folder_paths.get_output_directory(), "minimax_seg_cache", "_recovery")
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        return None


def _base_url() -> str:
    port = 8188
    try:
        from comfy.cli_args import args

        port = int(getattr(args, "port", 8188) or 8188)
    except Exception:
        pass
    return f"http://127.0.0.1:{port}"


def _read(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _write(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def _running_item(node_id) -> tuple | None:
    """The queue item (number, prompt_id, prompt, extra_data, outputs, ...) running this node."""
    try:
        from server import PromptServer

        q = PromptServer.instance.prompt_queue
        with q.mutex:
            items = list(q.currently_running.values())
    except Exception:
        return None
    for item in items:
        try:
            node = item[2].get(str(node_id))
            if isinstance(node, dict) and "Director" in str(node.get("class_type", "")):
                return item
        except Exception:
            continue
    return items[0] if len(items) == 1 else None


def _prompt_hash(prompt: dict) -> str:
    return hashlib.sha1(json.dumps(prompt, sort_keys=True, default=str).encode()).hexdigest()[:16]


def begin_run(node_id, enabled: bool) -> str | None:
    """Write the journal for this run. Returns its path, or None when off / unavailable."""
    global _active
    d = _dir()
    if d is None:
        return None
    path = os.path.join(d, f"node_{str(node_id or 'x').replace(os.sep, '_')}.json")
    if not enabled:
        try:
            os.remove(path)
        except OSError:
            pass
        return None
    item = _running_item(node_id)
    if item is None:
        log.warning("Auto-recover: could not find this run in the queue; recovery is off for it.")
        return None
    prompt, extra = item[2], dict(item[3] or {})
    extra.pop("client_id", None)
    phash = _prompt_hash(prompt)
    old = _read(path) or {}
    attempts = int(old.get("attempts", 0)) if old.get("prompt_hash") == phash else 0
    data = {
        "state": "running",
        "prompt_hash": phash,
        "attempts": attempts,
        "prompt": prompt,
        "extra_data": extra,
        "outputs": list(item[4] or []) if len(item) > 4 else [],
        "started": time.time(),
    }
    try:
        _write(path, data)
    except Exception as exc:
        log.warning("Auto-recover: could not write the journal (%s); recovery is off for this run.", exc)
        return None
    with _lock:
        _active = {"path": path, "since": time.time(), "beat": time.time()}
    if attempts:
        log.info("Auto-recover: resumed run, recovery %d of %d.", attempts, MAX_ATTEMPTS)
    return path


def beat() -> None:
    """Progress heartbeat from the running Director (each phase / sampling step)."""
    with _lock:
        if _active is not None:
            _active["beat"] = time.time()


def is_fatal(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(m in text for m in FATAL_MARKERS)


def end_run(path: str | None, exc: BaseException | None = None) -> None:
    """Finish the journal: delete it, or (GPU / memory error) mark it and restart ComfyUI."""
    global _active
    with _lock:
        _active = None
    if not path:
        return
    if exc is not None and is_fatal(exc):
        data = _read(path) or {}
        data["state"] = "recover"
        data["reason"] = f"{type(exc).__name__}: {exc}"[:500]
        try:
            _write(path, data)
        except Exception:
            pass
        log.error("Auto-recover: GPU / memory error (%s). Restarting ComfyUI to resume the run.", data["reason"])
        request_restart(data["reason"])
        return
    try:
        os.remove(path)
    except OSError:
        pass


def request_restart(reason: str, delay: float = 5.0) -> None:
    """Restart ComfyUI like the Manager's Restart: Comfy Desktop starts it again."""

    def _go():
        time.sleep(delay)
        try:
            req = urllib.request.Request(_base_url() + "/v2/manager/reboot", data=b"{}",
                                         headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=10)
            return
        except Exception as exc:
            log.warning("Auto-recover: Manager restart call failed (%s); restarting directly.", exc)
        session = os.environ.get("__COMFY_CLI_SESSION__")
        if session:
            try:
                open(session + ".reboot", "w").close()
            except OSError:
                pass
            os._exit(0)
        import sys

        os.execv(sys.executable, [sys.executable] + sys.argv)

    threading.Thread(target=_go, name="director-auto-recover-restart", daemon=True).start()


def _watchdog() -> None:
    while True:
        time.sleep(60)
        with _lock:
            act = dict(_active) if _active is not None else None
        if act is None:
            continue
        idle = time.time() - act["beat"]
        if idle < STALL_MINUTES * 60:
            continue
        data = _read(act["path"]) or {}
        data["state"] = "recover"
        data["reason"] = f"no progress for {int(idle // 60)} minutes"
        try:
            _write(act["path"], data)
        except Exception:
            pass
        log.error("Auto-recover: the run made no progress for %d minutes. Restarting ComfyUI to resume it.",
                  int(idle // 60))
        with _lock:
            globals()["_active"] = None
        request_restart(data["reason"], delay=1.0)


def _server_ready(timeout_s: float = 600) -> bool:
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            urllib.request.urlopen(_base_url() + "/api/queue", timeout=5)
            return True
        except Exception:
            time.sleep(3)
    return False


def _resume_pending() -> None:
    d = _dir()
    if d is None or not _server_ready():
        return
    time.sleep(RESUME_DELAY_S)
    for name in sorted(os.listdir(d)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(d, name)
        data = _read(path)
        if not data or data.get("state") not in ("running", "recover"):
            continue
        attempts = int(data.get("attempts", 0))
        if attempts >= MAX_ATTEMPTS:
            data["state"] = "gave_up"
            _write(path, data)
            log.error("Auto-recover: not resuming %s, it already failed %d times.", name, attempts)
            continue
        data["attempts"] = attempts + 1
        data["state"] = "queued"
        _write(path, data)
        body = {"prompt": data["prompt"], "extra_data": data.get("extra_data") or {}}
        if data.get("outputs"):
            body["partial_execution_targets"] = [str(o) for o in data["outputs"]]
        try:
            req = urllib.request.Request(_base_url() + "/prompt", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                pid = json.load(resp).get("prompt_id")
            log.warning("Auto-recover: re-queued the interrupted Director run (recovery %d of %d, prompt %s). "
                        "Finished segments load from cache.", data["attempts"], MAX_ATTEMPTS, pid)
        except Exception as exc:
            log.error("Auto-recover: could not re-queue the run (%s).", exc)


def start_background() -> None:
    """Start the watchdog and the resume check once per process."""
    global _threads_started
    if _threads_started:
        return
    _threads_started = True
    threading.Thread(target=_watchdog, name="director-auto-recover-watchdog", daemon=True).start()
    threading.Thread(target=_resume_pending, name="director-auto-recover-resume", daemon=True).start()

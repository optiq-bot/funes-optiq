#!/usr/bin/env python3
"""The MCP server OptiQ Code starts: `funes mcp`, with a worker beside it.

    serve.py [MEMORY]

OptiQ Code starts its MCP servers when it opens and stops them when it closes, so the
worker lives as long as the session does. It looks for conversations saved since its last
look and indexes them. This process then becomes `funes mcp`, which leaves nothing between
OptiQ Code and funes.

A run is indexed when it ends, not while it is going: the model and funes's embeddings
share one GPU.
"""
from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert import sweep  # noqa: E402

POLL_S = float(os.environ.get("FUNES_OPTIQ_POLL_S", 15))
# OptiQ Code saves the conversation just after it stops its MCP servers.
SETTLE_S = float(os.environ.get("FUNES_OPTIQ_SETTLE_S", 5))
BUSY = 75       # another funes holds the memory
STATE = HERE / "state"
LOG = HERE / "funes-sync.log"


def funes() -> str:
    return os.environ.get("FUNES_BIN") or "funes"


def sessions_root() -> Path:
    home = os.environ.get("OPTIQ_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".optiq"
    return base / "code" / "sessions"


def spool_dir() -> Path:
    home = os.environ.get("FUNES_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".funes"
    return base / "spool" / (os.environ.get("FUNES_AGENT_ID") or "optiq-code")


def log(message: str) -> None:
    try:
        with LOG.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")
    except OSError:
        pass


def run(*args: str) -> int:
    try:
        with LOG.open("ab") as out:
            return subprocess.run([funes(), *args], stdin=subprocess.DEVNULL,
                                  stdout=out, stderr=out).returncode
    except OSError as e:
        log(f"{funes()}: {e}")
        return 127


def index() -> bool:
    """One index run over the spool, waiting for another funes to finish first."""
    harness = os.environ.get("FUNES_AGENT_ID") or "optiq-code"
    for _ in range(5):
        code = run("index", "--harness", harness)
        if code != BUSY:
            break
        time.sleep(2)
    log("index: ok" if code == 0 else f"index: exit {code}")
    return code == 0


def step() -> bool:
    """Convert and index what changed. Two sessions can be open, so one worker at a time."""
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spool = spool_dir()
        written, errors = sweep(sessions_root(), spool, STATE)
        for line in errors:
            log(f"convert: {line}")
        # A file left from before is one an earlier index run did not get to.
        return index() if written or any(spool.glob("*.jsonl")) else False


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def watch(pid: int, memory: str | None) -> None:
    """Index until process `pid` is gone, then once more, and publish if a memory is bound."""
    pending, refused = False, None
    while alive(pid):
        # After a failure, wait for something new rather than fail every few seconds.
        state = _signature()
        if state != refused:
            ok = step()
            pending = pending or ok
            refused = _signature()
        for _ in range(int(max(1, POLL_S / 0.5))):
            if not alive(pid):
                break
            time.sleep(min(0.5, POLL_S))
    time.sleep(SETTLE_S)
    pending = step() or pending
    if memory and pending:
        code = run("push", memory)
        log("push: ok" if code == 0 else
            "push: secrets held back; run `funes scrub`" if code == 2 else f"push: exit {code}")


def _signature() -> tuple:
    """Changes when a conversation is saved."""
    out = []
    for p in sessions_root().glob("*/*.messages.json"):
        try:
            out.append((str(p), p.stat().st_mtime_ns))
        except OSError:
            pass
    return tuple(sorted(out))


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--watch"]:
        return watch(int(args[1]), args[2] if len(args) > 2 else None)
    memory = args[:1]
    try:
        # Its own session, so stopping the MCP server leaves it to index the last run.
        subprocess.Popen([sys.executable, __file__, "--watch", str(os.getpid()), *memory],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        log(f"worker: {e}")     # recall still works without it
    os.execvp(funes(), [funes(), "mcp", *memory])


if __name__ == "__main__":
    main()

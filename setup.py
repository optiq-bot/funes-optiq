"""Add funes to OptiQ Code, or take it out. Run by `setup`."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve  # noqa: E402
from convert import sweep  # noqa: E402

# Turns name the model that wrote them, which funes reads from this version on.
MIN_FUNES = (1, 15, 0)
# OptiQ Code gives an MCP server a short environment, so what funes needs is written into
# its entry. Never a token: funes reads the one `hf auth login` saved.
PASSED_ON = ("FUNES_HOME", "FUNES_AGENT_ID", "OPTIQ_HOME", "HF_HOME",
             "DO_NOT_TRACK", "FUNES_NO_TELEMETRY")


def config_path() -> Path:
    home = os.environ.get("OPTIQ_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".optiq"
    path = base / "mcp.json"
    return path.resolve() if path.is_symlink() else path


def read_config(path: Path) -> dict:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"mcpServers": {}}
    except ValueError as e:
        sys.exit(f"{path} is not valid JSON ({e}). Nothing was changed.")
    if not isinstance(config, dict) or not isinstance(config.get("mcpServers", {}), dict):
        sys.exit(f"{path} does not hold MCP servers. Nothing was changed.")
    # OptiQ also reads a file that is the servers alone, without the outer object.
    return config if "mcpServers" in config or not config else {"mcpServers": config}


def write_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    # Other servers can have API keys in here.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(config, indent=2) + "\n")
    os.replace(tmp, path)


def ours(entry) -> bool:
    return isinstance(entry, dict) and str(HERE / "serve.py") in (entry.get("args") or [])


def add(memory: str | None) -> None:
    command = serve.funes()
    try:
        said = subprocess.run([command, "--version"], capture_output=True, text=True).stdout
    except OSError:
        sys.exit(f"{command} did not start. Install funes first.")
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", said)
    if found and tuple(map(int, found.groups())) < MIN_FUNES:
        sys.exit(f"funes {found.group()} is too old for this integration, which needs "
                 f"{'.'.join(map(str, MIN_FUNES))}. Run `funes update`, then add it again.")
    path = config_path()
    config = read_config(path)
    servers = config.setdefault("mcpServers", {})
    if "funes" in servers and not ours(servers["funes"]):
        sys.exit(f"{path} already has an MCP server named funes. Run "
                 f"`optiq code mcp remove funes`, then add this again. Nothing was changed.")

    env = {"FUNES_BIN": shutil.which(command) or command,
           "HF_HUB_USER_AGENT_ORIGIN": "funes; agent/optiq-code"}
    env.update({k: os.environ[k] for k in PASSED_ON if os.environ.get(k)})
    servers["funes"] = {"command": sys.executable,
                        "args": [str(HERE / "serve.py"), *([memory] if memory else [])],
                        "env": env}

    # What is there already, so funes has it before the next session.
    serve.spool_dir().mkdir(parents=True, exist_ok=True)
    count, errors = sweep(serve.sessions_root(), serve.spool_dir(), serve.STATE)
    write_config(path, config)
    for line in errors:
        print(f"could not read {line}", file=sys.stderr)
    where = f"publishing to {memory}" if memory else "on this machine only"
    print(f"added funes to OptiQ Code, {where}. Sessions converted: {count}.")
    if importlib.util.find_spec("mcp") is None:
        print("OptiQ needs its MCP support to use it: pip install 'mlx-optiq[mcp]'")


def remove() -> None:
    path = config_path()
    config = read_config(path)
    servers = config.get("mcpServers", {})
    if ours(servers.get("funes")):
        del servers["funes"]
        write_config(path, config)
    # Copies of OptiQ Code's own sessions, which adding it again makes again.
    shutil.rmtree(serve.spool_dir(), ignore_errors=True)
    shutil.rmtree(serve.STATE, ignore_errors=True)
    serve.LOG.unlink(missing_ok=True)
    print("removed funes from OptiQ Code. Its memory and OptiQ Code's sessions are untouched.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["add"] and len(args) <= 2:
        add(args[1] if len(args) == 2 else None)
    elif args == ["remove"]:
        remove()
    else:
        sys.exit("usage: setup add [MEMORY] | setup remove")

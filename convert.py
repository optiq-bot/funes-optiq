#!/usr/bin/env python3
"""Convert OptiQ Code sessions into funes turns files (docs/funes-jsonl.md).

    convert.py <sessions-root> <spool-dir> <state-dir>

OptiQ Code keeps a session as files that share a stem:

    <id>.jsonl           what was asked and how each run ended, with times
    <id>.messages.json   the conversation, saved when a run ends
    <id>.live.jsonl      the conversation so far, while a run is going
    <id>.calls.jsonl     the time and the model of each model call

A resumed session can come back with old tool output shortened, or with fewer
messages than it had. funes wants a turn's id and position never to change, so the
turns already written for a session are kept in the state directory: a turn it has is
left as it was, and a new one goes at the end.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HARNESS = "optiq-code"
MESSAGES = ".messages.json"
LIVE = ".live.jsonl"
# What funes answers is in the memory already. Indexed again, recall would find copies of
# itself, and a passage cut short can hold part of a secret the check before a push misses.
OWN_TOOLS = "mcp__funes__"
# A run appends to its live file after every model turn. One left alone this long belongs
# to a run that was killed, and it is all there is of that conversation.
ABANDONED_S = 30 * 60


def _records(path: Path) -> list:
    """The JSON objects of a JSONL file, without a half-written last line."""
    out = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def _stamp(seconds: float) -> str:
    at = datetime.fromtimestamp(seconds, timezone.utc)
    return at.strftime("%Y-%m-%dT%H:%M:%S.") + f"{at.microsecond // 1000:03d}Z"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content
                         if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _clean(value: str) -> str:
    """Without lone surrogates, which are not valid in the JSON funes reads."""
    return value.encode("utf-8", "replace").decode("utf-8")


def _call(fn: dict) -> tuple:
    """A tool call's name and arguments. OptiQ Code can put MCP tools behind one tool,
    `mcp_call`; what counts is the tool it was asked for."""
    name, args = fn.get("name"), fn.get("arguments")
    if name == "mcp_call":
        try:
            inner = json.loads(args) if isinstance(args, str) else args
            real = inner.get("tool") or inner.get("name")
            if real:
                name, args = real, inner.get("arguments", inner.get("args", {}))
        except (AttributeError, ValueError):
            pass
    return name, args


def _blocks(message: dict, tool_names: dict) -> list:
    role, blocks = message.get("role"), []
    text = _clean(_text(message.get("content")))
    if role == "tool":
        if not text.strip():
            return []
        block = {"block_type": "tool_result", "text": text}
        call = message.get("tool_call_id")
        if tool_names.get(call, "").startswith(OWN_TOOLS):
            return []
        if call:
            if tool_names.get(call):
                block["tool_name"] = tool_names[call]
            block["tool_use_id"] = str(call)
        return [block]
    if role == "user":
        # OptiQ Code puts this in front of the first request of a session.
        text = text.removeprefix("GOAL:\n")
    thinking = message.get("reasoning_content")
    if isinstance(thinking, str) and thinking.strip():
        blocks.append({"block_type": "thinking", "text": _clean(thinking)})
    if text.strip():
        blocks.append({"block_type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        name, args = _call(call.get("function") or {})
        block = {"block_type": "tool_use",
                 "text": _clean(args if isinstance(args, str) else json.dumps(args or {}))}
        if name:
            block["tool_name"] = str(name)
        if call.get("id"):
            block["tool_use_id"] = str(call["id"])
            tool_names[call["id"]] = block.get("tool_name", "")
        blocks.append(block)
    return blocks


def _identity(message: dict, seen: dict) -> str:
    """A turn's id. A tool call and its result are named by the call, so shortening the
    output does not make a new turn; anything else is named by what it says, and by how
    many times it was said before."""
    calls = [str(c["id"]) for c in message.get("tool_calls") or [] if c.get("id")]
    if message.get("tool_call_id"):
        key = f"result {message['tool_call_id']}"
    elif calls:
        key = "calls " + " ".join(calls)
    else:
        key = f"{message.get('role')} {_text(message.get('content'))}"
    digest = hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:16]
    nth = seen[digest] = seen.get(digest, 0) + 1
    return digest if nth == 1 else f"{digest}-{nth}"


class _Clock:
    """When each turn happened, and which model answered.

    Messages carry no time. The event log has one for every request, and the calls log
    one for every model call, so a request takes its own time, each answer after it the
    time its call finished, and everything else the time of the turn before."""

    def __init__(self, stem: Path, fallback: float):
        events = [e for e in _records(stem.with_name(stem.name + ".jsonl"))
                  if isinstance(e.get("ts"), (int, float))]
        self.inputs = [e for e in events if e.get("kind") == "input"]
        self.calls = [c for c in _records(stem.with_name(stem.name + ".calls.jsonl"))
                      if c.get("status") == "ok" and isinstance(c.get("at"), (int, float))]
        self.cwd = None
        self.models = []
        for e in events:
            if e.get("kind") != "meta":
                continue
            try:
                meta = json.loads(e["text"])
            except (KeyError, TypeError, ValueError):
                continue
            self.cwd = meta.get("repo") or self.cwd
            if meta.get("model"):
                self.models.append((e["ts"], str(meta["model"])))
        self.now = events[0]["ts"] if events else fallback

    def tick(self, message: dict):
        """Advance to this message; returns (time, model)."""
        model = None
        if message.get("role") == "user":
            text = _text(message.get("content"))
            for i, event in enumerate(self.inputs):
                asked = str(event.get("text", "")).strip()
                if asked and asked in text:
                    self.now = max(self.now, event["ts"])
                    del self.inputs[:i + 1]
                    break
        elif message.get("role") == "assistant":
            until = self.inputs[0]["ts"] if self.inputs else float("inf")
            while self.calls and self.calls[0]["at"] < self.now - 1:
                self.calls.pop(0)
            if self.calls and self.calls[0]["at"] < until:
                call = self.calls.pop(0)
                self.now = max(self.now, call["at"] + float(call.get("seconds") or 0))
                model = call.get("model")
            if not model:
                before = [m for ts, m in self.models if ts <= self.now + 1]
                model = before[-1] if before else (self.models[0][1] if self.models else None)
        return self.now, model


def turns_of(stem: Path, messages: list, kept: list) -> list:
    """The turns of one session: those `kept` from earlier conversions, then the new ones."""
    turns = list(kept)
    have = {t["turn_uuid"] for t in kept}
    seen, names = {}, {}
    source = stem.with_name(stem.name + MESSAGES)
    clock = _Clock(stem, source.stat().st_mtime if source.exists() else time.time())
    for message in messages:
        # The system prompt is OptiQ Code's own text, the same in every session.
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant", "tool"):
            continue
        blocks = _blocks(message, names)
        uuid = _identity(message, seen)
        at, model = clock.tick(message)
        if not blocks or uuid in have:
            continue
        have.add(uuid)
        turn = {"format": 1, "session_id": stem.name, "turn_uuid": uuid, "seq": len(turns),
                "ts": _stamp(at), "role": message["role"], "harness": HARNESS, "blocks": blocks}
        if clock.cwd:
            turn["cwd"] = clock.cwd
        if turns:
            turn["parent_uuid"] = turns[-1]["turn_uuid"]
        if model and message["role"] == "assistant":
            turn["model"] = model
        turns.append(turn)
    return turns


def _write(path: Path, body: str, mtime: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Not a `.jsonl` name, so a `funes index` running now does not list it.
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body)
    os.utime(tmp, (mtime, mtime))
    os.replace(tmp, path)


def convert(source: Path, spool: Path, state: Path) -> bool:
    """One session's `.messages.json` or `.live.jsonl` into the spool. False when it holds
    no turn the state directory does not have."""
    if source.name.endswith(LIVE):
        stem, messages = source.with_name(source.name[:-len(LIVE)]), _records(source)
    else:
        stem = source.with_name(source.name[:-len(MESSAGES)])
        messages = json.loads(source.read_text(encoding="utf-8"))
    ledger = state / f"{stem.name}.turns"
    kept = _records(ledger)
    turns = turns_of(stem, messages if isinstance(messages, list) else [], kept)
    if len(turns) == len(kept):
        return False
    body = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in turns)
    mtime = source.stat().st_mtime
    # The spool first: if this stops in between, the next sweep writes the same file again.
    _write(spool / f"{stem.name}.funes.jsonl", body, mtime)
    _write(ledger, body, mtime)
    return True


def sources(root: Path, now: float | None = None) -> list:
    """The conversation files to read: saved ones, and the live files of killed runs."""
    now = time.time() if now is None else now
    out = [p for p in root.glob(f"*/*{MESSAGES}")]
    for p in root.glob(f"*/*{LIVE}"):
        try:
            if now - p.stat().st_mtime > ABANDONED_S:
                out.append(p)
        except OSError:
            pass    # the run ended and removed it
    return sorted(out)


def sweep(root: Path, spool: Path, state: Path) -> tuple[int, list]:
    """Convert every session changed since the last sweep. Returns how many had new turns,
    and what could not be read, which the next sweep tries again."""
    marks_file = state / "marks.json"
    try:
        marks = json.loads(marks_file.read_text())
    except (OSError, ValueError):
        marks = {}
    written, errors = 0, []
    for source in sources(root):
        try:
            st = source.stat()
            mark = [st.st_mtime_ns, st.st_size]
            if marks.get(str(source)) == mark:
                continue
            written += convert(source, spool, state)
            marks[str(source)] = mark
        except Exception as e:      # noqa: BLE001 - one bad session must not cost the others
            errors.append(f"{source.name}: {type(e).__name__}: {e}")
    _write(marks_file, json.dumps(marks), time.time())
    return written, errors


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: convert.py <sessions-root> <spool-dir> <state-dir>")
    count, failed = sweep(*(Path(a) for a in sys.argv[1:]))
    for line in failed:
        print(line, file=sys.stderr)
    print(count)

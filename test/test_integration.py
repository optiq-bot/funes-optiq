"""Run with `python3 -m unittest discover test`. Needs neither funes nor OptiQ."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import convert  # noqa: E402

FIELDS = {"format", "session_id", "turn_uuid", "seq", "ts", "role", "harness", "cwd",
          "parent_uuid", "model", "blocks"}
T0 = 1_790_000_000.0
CHAT = [
    {"role": "system", "content": "You are OptiQ Code."},
    {"role": "user", "content": "GOAL:\nfix the date parser"},
    {"role": "assistant", "content": "", "reasoning_content": "Look at the file.",
     "tool_calls": [{"id": "c1", "type": "function",
                     "function": {"name": "read", "arguments": "{\"path\": \"dates.py\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "def parse(s): ..."},
    {"role": "assistant", "content": "It ignored the timezone. Fixed."},
]
MORE = [{"role": "user", "content": "thanks"}, {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "thanks"}, {"role": "assistant", "content": "Done."}]

FAKE_FUNES = """#!/bin/sh
echo "$@" >> "$FUNES_FAKE_LOG"
case "$1" in
  --version) echo "funes ${FUNES_FAKE_VERSION:-1.15.0}" ;;
  index) rm -f "$FUNES_HOME"/spool/optiq-code/*.jsonl ;;
  mcp) cat ;;
esac
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.optiq, self.home = self.tmp / "optiq", self.tmp / "funes"
        self.root = self.optiq / "code" / "sessions"
        self.project = self.root / "demo-12345678"
        self.project.mkdir(parents=True)
        self.spool, self.state = self.tmp / "spool", self.tmp / "state"

    def save(self, messages, sid="s1", age=0.0):
        self.project.joinpath(f"{sid}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
            {"kind": "meta", "ts": T0, "text": json.dumps({"model": "m/one", "repo": "/work/demo"})},
            {"kind": "input", "ts": T0 + 1, "text": "fix the date parser"},
            {"kind": "input", "ts": T0 + 100, "text": "thanks"},
        ]))
        self.project.joinpath(f"{sid}.calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in [
            {"at": T0 + 2, "seconds": 3, "status": "ok", "model": "m/one"},
            {"at": T0 + 6, "seconds": 1, "status": "error", "model": "m/one"},
            {"at": T0 + 8, "seconds": 2, "status": "ok", "model": "m/two"},
        ]))
        path = self.project / f"{sid}.messages.json"
        path.write_text(json.dumps(messages))
        os.utime(path, (time.time() - age,) * 2)
        return path

    def sweep(self):
        return convert.sweep(self.root, self.spool, self.state)

    def turns(self, sid="s1"):
        return [json.loads(x) for x in (self.spool / f"{sid}.funes.jsonl").read_text().splitlines()]


class Convert(Base):
    def test_a_session_becomes_the_expected_turns(self):
        self.save(CHAT)
        self.assertEqual(self.sweep(), (1, []))
        turns = self.turns()
        self.assertEqual([t["role"] for t in turns], ["user", "assistant", "tool", "assistant"])
        self.assertEqual([t["blocks"] for t in turns], [
            [{"block_type": "text", "text": "fix the date parser"}],
            [{"block_type": "thinking", "text": "Look at the file."},
             {"block_type": "tool_use", "text": "{\"path\": \"dates.py\"}",
              "tool_name": "read", "tool_use_id": "c1"}],
            [{"block_type": "tool_result", "text": "def parse(s): ...",
              "tool_name": "read", "tool_use_id": "c1"}],
            [{"block_type": "text", "text": "It ignored the timezone. Fixed."}]])
        self.assertEqual([t["ts"] for t in turns],
                         [convert._stamp(T0 + s) for s in (1, 5, 5, 10)])
        self.assertEqual([t.get("model") for t in turns], [None, "m/one", None, "m/two"])
        self.assertEqual({t["cwd"] for t in turns}, {"/work/demo"})
        for i, t in enumerate(turns):
            self.assertLessEqual(set(t), FIELDS)
            self.assertEqual(t["seq"], i)
            self.assertNotIn(":", t["turn_uuid"])

    def test_what_funes_answers_is_not_indexed_again(self):
        def call(cid, name, args):
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}]}
        ask = {"query": "date parser"}
        self.save([
            {"role": "user", "content": "GOAL:\nfix the date parser"},
            call("a", "mcp__funes__recall", ask), {"role": "tool", "tool_call_id": "a", "content": "OLD"},
            call("b", "mcp_call", {"tool": "mcp__funes__recall", "arguments": ask}),
            {"role": "tool", "tool_call_id": "b", "content": "OLD"},
            call("c", "mcp_call", {"tool": "mcp__other__find", "arguments": ask}),
            {"role": "tool", "tool_call_id": "c", "content": "NEW"},
            call("d", "mcp_call", "not an object"), {"role": "tool", "tool_call_id": "d", "content": "ERROR"},
        ])
        self.assertEqual(self.sweep(), (1, []))
        blocks = [b for t in self.turns() for b in t["blocks"]]
        self.assertEqual([(b.get("tool_name"), json.loads(b["text"])) for b in blocks
                          if b["block_type"] == "tool_use"],
                         [("mcp__funes__recall", ask)] * 2
                         + [("mcp__other__find", ask), ("mcp_call", "not an object")])
        self.assertEqual([b["text"] for b in blocks if b["block_type"] == "tool_result"], ["NEW", "ERROR"])

    def test_more_messages_leave_the_first_turns_as_they_were(self):
        self.save(CHAT, age=60)
        self.sweep()
        before = self.turns()
        self.assertEqual(self.sweep(), (0, []))
        self.save(CHAT + MORE)
        self.assertEqual(self.sweep(), (1, []))
        after = self.turns()
        self.assertEqual(after[:4], before)
        self.assertEqual(len(after), 8)     # the repeated words are turns of their own
        self.assertEqual(len({t["turn_uuid"] for t in after}), 8)

    def test_a_compacted_or_rewound_session_keeps_its_turns(self):
        self.save(CHAT, age=60)
        self.sweep()
        before = self.turns()
        short = [dict(m) for m in CHAT]
        short[3]["content"] = "[old output removed]"
        self.save(short, age=30)
        self.assertEqual(self.sweep(), (0, []))
        self.save(CHAT[:2] + [{"role": "assistant", "content": "Another way."}])
        self.assertEqual(self.sweep(), (1, []))
        after = self.turns()
        self.assertEqual(after[:4], before)
        self.assertEqual([t["seq"] for t in after], [0, 1, 2, 3, 4])

    def test_one_broken_session_does_not_stop_the_others(self):
        self.save(CHAT)
        self.project.joinpath("bad.messages.json").write_text("{not json")
        count, errors = self.sweep()
        self.assertEqual(count, 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(self.sweep()[1]), 1)   # tried again

    def test_a_live_file_is_read_only_once_its_run_is_dead(self):
        live = self.project / "s2.live.jsonl"
        live.write_text("".join(json.dumps(m) + "\n" for m in CHAT) + '{"role": "assi')
        self.assertEqual(self.sweep()[0], 0)
        os.utime(live, (time.time() - 3600,) * 2)
        self.assertEqual(self.sweep(), (1, []))
        self.assertEqual(len(self.turns("s2")), 4)


class Installed(Base):
    """The bundle copied to where funes puts it, run with a fake `funes`."""

    def setUp(self):
        super().setUp()
        self.bundle = self.home / "agents" / "optiq-code"
        self.bundle.mkdir(parents=True)
        for name in ("manifest.json", "setup", "setup.py", "serve.py", "convert.py"):
            shutil.copy2(ROOT / name, self.bundle)
        fake = self.tmp / "bin" / "funes"
        fake.parent.mkdir()
        fake.write_text(FAKE_FUNES)
        fake.chmod(0o755)
        self.calls = self.tmp / "calls"
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.tmp), "OPTIQ_HOME": str(self.optiq),
                    "FUNES_HOME": str(self.home), "FUNES_BIN": str(fake),
                    "FUNES_AGENT_ID": "optiq-code", "FUNES_FAKE_LOG": str(self.calls),
                    "FUNES_OPTIQ_POLL_S": "0.2", "FUNES_OPTIQ_SETTLE_S": "0.5"}
        self.config = self.optiq / "mcp.json"

    def setup_(self, *args, **env):
        return subprocess.run([str(self.bundle / "setup"), *args], env={**self.env, **env},
                              capture_output=True, text=True, stdin=subprocess.DEVNULL)

    def test_add_twice_then_remove_leaves_the_other_servers_alone(self):
        other = {"command": "npx", "args": ["fs"], "env": {"KEY": "x"}, "enabled": False}
        self.config.write_text(json.dumps({"mcpServers": {"fs": other}, "note": 1}))
        self.save(CHAT)
        for _ in range(2):
            done = self.setup_("add", "me/memory", HF_TOKEN="secret")
            self.assertEqual(done.returncode, 0, done.stderr)
        text = self.config.read_text()
        entry = json.loads(text)["mcpServers"]["funes"]
        self.assertEqual(entry["args"], [str(self.bundle.resolve() / "serve.py"), "me/memory"])
        self.assertEqual(entry["env"]["FUNES_HOME"], str(self.home))
        self.assertNotIn("secret", text)
        self.assertEqual(stat.S_IMODE(self.config.stat().st_mode), 0o600)
        self.assertTrue((self.home / "spool/optiq-code/s1.funes.jsonl").exists())
        self.assertEqual(self.setup_("remove").returncode, 0)
        self.assertEqual(json.loads(self.config.read_text()), {"mcpServers": {"fs": other}, "note": 1})
        self.assertFalse((self.home / "spool/optiq-code").exists())
        self.assertTrue((self.project / "s1.messages.json").exists())

    def test_add_refuses_what_it_should_not_touch(self):
        for text, env in (("{broken", {}),
                          (json.dumps({"mcpServers": {"funes": {"command": "mine"}}}), {}),
                          ('{"mcpServers": {}}', {"FUNES_FAKE_VERSION": "1.14.9"})):
            self.config.write_text(text)
            self.assertNotEqual(self.setup_("add", **env).returncode, 0)
            self.assertEqual(self.config.read_text(), text)

    def test_the_server_passes_stdio_and_indexes_a_session_saved_after_it_stops(self):
        self.assertEqual(self.setup_("add", "me/memory").returncode, 0)
        entry = json.loads(self.config.read_text())["mcpServers"]["funes"]
        server = subprocess.Popen([entry["command"], *entry["args"]],
                                  env={**self.env, **entry["env"]},
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        said, _ = server.communicate('{"jsonrpc": "2.0"}\n', timeout=20)
        self.assertEqual(said, '{"jsonrpc": "2.0"}\n')
        self.save(CHAT)
        until = time.time() + 20
        while time.time() < until and "push" not in self.calls.read_text():
            time.sleep(0.1)
        self.assertIn("index --harness optiq-code\npush me/memory", self.calls.read_text())


if __name__ == "__main__":
    unittest.main()

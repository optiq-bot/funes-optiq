# funes for OptiQ Code

Adds [funes](https://github.com/huggingface/funes) to OptiQ Code, the coding agent in [OptiQ](https://mlx-optiq.com). OptiQ Code can then search your past sessions, including the ones you had in Claude Code, Codex, pi or any other agent funes is set up for.

| Piece | How |
| --- | --- |
| Read tools | `recall`, `get`, `sessions`, `sketch`, `scan` and `status`, from `funes mcp`, added to `~/.optiq/mcp.json` |
| Indexing | Each time OptiQ Code finishes a request, that conversation is converted and indexed |
| Publishing | With a memory on the Hugging Face Hub, `funes push` when you close OptiQ Code |
| Past sessions | Converted when you add it |

## Install

You need funes 1.15.0 or newer, and OptiQ with its MCP support:

```bash
pip install 'mlx-optiq[mcp]'
```

Then:

```bash
git clone https://github.com/optiq-bot/funes-optiq
funes add optiq-code --from "$PWD/funes-optiq"
```

funes asks before it runs an integration from outside its own catalog. Your memory stays on this machine unless you name one on the Hub:

```bash
funes add optiq-code <user|org>/funes-memory --from "$PWD/funes-optiq"
```

Publishing also needs [TruffleHog](https://github.com/trufflesecurity/trufflehog), which funes uses to check for credentials before each push.

Start `optiq code` as usual and ask about earlier work, for example "what did we decide about the date parser last week?".

The first search downloads a ranking model of about 600 MB, which can take longer than the two minutes OptiQ Code gives a tool. Run one search yourself first and it will be ready:

```bash
funes recall "anything"
```

In the terminal app, OptiQ Code asks before it uses these tools. It does not offer them in plan mode. Both are because funes does not mark the tools as read-only yet ([funes#339](https://github.com/huggingface/funes/issues/339)).

To take it out:

```bash
funes remove optiq-code
```

That removes the MCP entry, the converted copies and the integration's files. Your funes memory, your OptiQ Code sessions and your other MCP servers stay.

## How it works

OptiQ Code starts its MCP servers when it opens and stops them when it closes. `serve.py` is the server it starts. It launches a small worker and then becomes `funes mcp`. Every 15 seconds the worker looks for conversations OptiQ Code has saved, converts them and runs `funes index`. After OptiQ Code closes it does this once more, publishes if a memory is bound, and exits.

A conversation is saved when a request finishes, so work still in progress is not searchable yet. This also keeps funes from competing with a local model for the GPU while it is answering.

Headless runs (`optiq code launch -p`) are indexed the same way. If a run is killed, its conversation is picked up from the live file once that file has been quiet for 30 minutes.

## What gets indexed

- Your requests, the model's answers and reasoning, tool calls and tool output. Not the system prompt.
- What the model searched for in funes, but not what funes answered. That is in your memory already, and indexing it again would fill searches with copies.
- The project folder, the model that wrote each answer, and times taken from OptiQ Code's own logs.
- When a session is compacted or rewound, turns already converted stay as they were and new ones are added after them.

Sessions can contain anything your tools printed. If the check finds a credential, funes holds back the parts of the session that contain it, publishes the rest, and says so in the log; `funes scrub` redacts them. Read funes's [notes on publishing](https://github.com/huggingface/funes/blob/main/docs/push.md) before you share a memory.

## Settings

`OPTIQ_HOME`, `FUNES_HOME`, `HF_HOME`, `DO_NOT_TRACK` and `FUNES_NO_TELEMETRY` are recorded when you add the integration. Add it again after changing one. Tokens are never written to the config; funes uses the one saved by `hf auth login`.

The log is `~/.funes/agents/optiq-code/funes-sync.log`.

## Converting by hand

```bash
python3 convert.py ~/.optiq/code/sessions /tmp/turns /tmp/turns-state
funes index --check /tmp/turns
```

## Tests

```bash
python3 -m unittest discover test
```

The tests use a stand-in for `funes` and temporary folders. Version 0.1.0 was also checked by hand with funes 1.15.0 and OptiQ 0.9.2, including publishing to a private memory on the Hub.

## Compatibility

OptiQ 0.9 or newer, on a Mac with Apple Silicon. Problems and questions: [issues](https://github.com/optiq-bot/funes-optiq/issues).

# Jetson · Q8 measurements

[Q4 vs Q8](../closure/8bit.md) · [Manifest](freeze.json) · [Weights](weights.sha256) · [Logs](files.sha256)

On 2026-12-21, 15 configurations each ran 400 test cases. Seven also ran the same 200 conditional confirmation cases. The `blind` suffix is historical. These runs reused existing merged LoRA weights; Base and Prompt share one model per size.

Each prediction contains the request’s VDD_IN samples. Separate thermal logs record board state. The first batch stopped before loading 4B. The resumed 4B batch retained the 6,050 MiB loading threshold and the same server settings.

## Reproduction

`./n12 verify-report` checks the archive offline. Board runs use the [deployment scripts](../../platforms/jetson/README.md) and [Q8 exports](../../platforms/workstation/gguf_export/export_q8.sh). The weights must match the manifest paths. Copy `freeze.json` and [blind.jsonl](../e4/blind.jsonl) into a fresh `outputs/jetson-q8/` on the board.

```bash
cd ~/projects/N12
.venv/bin/python -u orin/q8_queue.py
```

The [queue](../../platforms/jetson/experiments/q8_queue.py) accepts optional run IDs. It locks the experiment, checks that the default server is idle and attempts to restore it afterwards. It rejects previously started runs.

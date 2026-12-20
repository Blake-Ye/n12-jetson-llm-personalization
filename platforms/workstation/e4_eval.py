"""Use the frozen Frigg llama.cpp process and prompt for E4 regression checks."""
import sys
import json
import hashlib
from pathlib import Path
import imatrix_probe as p
from transformers import AutoTokenizer

out = Path(sys.argv[1])
p.RUN = Path('../n12-weighted-17b8nkWam7F')
p.OUT = out/'eval'
p.OUT.mkdir(exist_ok=True)
assert p.SYSTEM == (p.RUN/'prompts/base.md').read_text()
p.TOKENIZER = AutoTokenizer.from_pretrained(p.RUN/'model/merged',local_files_only=True)
data = Path('conditional-v1')
raw = (data/'holdout.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((data/'freeze.json').read_text())['holdout_sha256']
for q in [4,8]:
    key = f'17-E4-q{q}'
    p.MODELS[key] = str(out/f'17-lora-q{q}.gguf')
    p.evaluate(key,18175,'val')
    p.evaluate(key,18175,'holdout',rows=list(map(json.loads,raw.splitlines())))

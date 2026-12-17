"""Run from the existing conditional experiment directory on Frigg."""
import hashlib
import json
from pathlib import Path
import sys
import imatrix_probe as p
from transformers import AutoTokenizer

out = Path(sys.argv[1])
p.OUT = out/'eval'
p.OUT.mkdir(exist_ok=True)
data = Path('conditional-v1')
raw = (data/'holdout.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((data/'freeze.json').read_text())['holdout_sha256']
models = {'06-E3-q8': out/'06-lora-q8.gguf'}
if sys.argv[2] in ('17', '17q8'):
    p.RUN = Path('../n12-weighted-17b8nkWam7F')
    assert p.SYSTEM == (p.RUN/'prompts/base.md').read_text()
    p.TOKENIZER = AutoTokenizer.from_pretrained(p.RUN/'model/merged',local_files_only=True)
    models = {
        '17-E0-bf16': Path('../orin-q4-v6/Qwen3-1.7B-lora.bf16.gguf'),
        '17-E0-q4': Path('../orin-q4-v6/Qwen3-1.7B-lora-Q4_K_M.gguf'),
        '17-E3-bf16': out/'17-lora-bf16.gguf',
        '17-E3-q4': out/'17-lora-q4.gguf'}
if sys.argv[2] == '17q8':
    models = {'17-E3-q8': out/'17-lora-q8.gguf'}
for key, model in models.items():
    p.MODELS[key] = str(model)
    p.evaluate(key,18175,'val')
    p.evaluate(key,18175,'holdout',rows=list(map(json.loads,raw.splitlines())))

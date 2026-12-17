"""Frigg: evaluate frozen conditional subset with original weighted Q4 LoRAs."""
import json
import hashlib
import sys
from pathlib import Path
sys.path.insert(0,'../conditional-F95MKzQx')
import imatrix_probe as p
from transformers import AutoTokenizer

p.OUT=Path(sys.argv[1])
raw=Path('../conditional-F95MKzQx/conditional-v1/holdout.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='5ee84a038b90a36bef045df6449c03239d4d986fbb985c8542640d8612c147b7'
rows=[r for r in map(json.loads,raw.splitlines()) if r['query_type']=='conditional']
assert len(rows)==200
for size,run in [('1.7B','n12-weighted-17b8nkWam7F'),('4B','n12-weighted-4bB6mqWuig')]:
    p.TOKENIZER=AutoTokenizer.from_pretrained('../'+run+'/model/merged',local_files_only=True)
    p.MODELS[size]=f'Qwen3-{size}-lora-Q4_K_M.gguf'
    p.evaluate(size,18174,'val',rows=rows)

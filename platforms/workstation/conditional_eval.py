"""Run frozen val and paired generalization checks after all three training jobs."""
import hashlib
import json
from pathlib import Path
import imatrix_probe as probe

data = Path('conditional-v1')
raw = (data/'holdout.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest() == json.loads((data/'freeze.json').read_text())['holdout_sha256']
probe.OUT = Path('eval')
probe.OUT.mkdir(exist_ok=True)
for dataset in ('val', 'holdout'):
    rows = probe.split('val') if dataset == 'val' else list(map(json.loads, raw.splitlines()))
    for variant in ('E0', 'E1', 'E2', 'E3'):
        for precision in ('bf16', 'q4'):
            key = f'{variant}-{precision}'
            model = (Path('../orin-q4-v6')/probe.MODELS[precision] if variant == 'E0'
                     else Path(variant)/f'{precision}.gguf')
            probe.MODELS[key] = str(model)
            probe.evaluate(key, 18173, dataset, rows=rows)

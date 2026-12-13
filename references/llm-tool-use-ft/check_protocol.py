"""Run on Frigg from the login directory to compare protocol embeddings."""

import json
import sys
from pathlib import Path
from safetensors import safe_open
from transformers import AutoTokenizer

src = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
row = next(
    r
    for r in map(json.loads, (src / "v6/train.jsonl").open())
    if r["messages"][2].get("tool_calls")
)
kw = dict(tools=row["tools"], tokenize=False, enable_thinking=False)
prefix = tok.apply_chat_template(row["messages"][:2], add_generation_prompt=True, **kw)
target = tok.apply_chat_template(
    row["messages"][:3], add_generation_prompt=False, **kw
)[len(prefix) :]
tags = [
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
]
idx = [tok.convert_tokens_to_ids(t) for t in tags]
proof = dict(
    ids=dict(zip(tags, idx)),
    target=target,
    training_target_ids=tok.encode(target, add_special_tokens=False),
)
for name, folder in [
    ("raw", src.parent / "n12-v6-preNJE894XR/backbone"),
    ("merged", src / "model/merged"),
    ("posttrained_lora", src.parent / "n12-v6-5dt9VGV0/model/merged"),
]:
    with safe_open(
        str(folder / "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        w = f.get_tensor("model.embed_tokens.weight")
        if name == "raw":
            original = w[idx].clone()
        proof[name] = {
            "unchanged_from_raw": bool((w[idx] == original).all()),
            "tied": json.load(open(folder / "config.json"))["tie_word_embeddings"],
            "separate_head": "lm_head.weight" in f.keys(),
            "unique_vectors": w[idx].unique(dim=0).size(0),
            "max_tool_pair_abs_diff": (w[idx[2]] - w[idx[3]]).abs().max().item(),
            "ids_identical_to_open": (w == w[idx[2]])
            .all(-1)
            .nonzero()
            .flatten()
            .tolist()[:32],
        }
print(json.dumps(proof, indent=2))

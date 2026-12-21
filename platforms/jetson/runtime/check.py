"""Check v6 split and template parity against frozen Frigg validation inputs."""
from replay import ROOT, hashlib, json, renderer, _case_steps, power_reader

def check():
    folder = ROOT / "data/v6"
    for split, digest in json.loads((folder/"manifest.json").read_text())["sha256"].items():
        if split in ("val", "test"):
            if hashlib.sha256((folder/f"{split}.jsonl").read_bytes()).hexdigest() != digest:
                raise ValueError(split)
    row = json.loads((folder/"val.jsonl").read_text().splitlines()[0])
    template = renderer()
    # Hash the complete first turn to catch changes in tool schemas or chat formatting.
    for name, expected in {
        "base": "d927ca2c4499127b1356286a12f4911f7f1186bd76f9ee9bf6bc52677bdea911",
        "prompt": "afa3c4b68d5df6b7e38ff9d1861747c4a5e2ea44b24e478a3164533b6060bba0",
        "zero": "6bb67c3f13027edb26f8d86c773ba7d60b3063091b20b9aaa454bea7d1fc6d18",
    }.items():
        system = (ROOT/f"prompts/{name}.md").read_text() if name != "zero" else ""
        prompt = template.render(messages=next(_case_steps(row, 0, system)), tools=row["tools"],
                                 add_generation_prompt=True, enable_thinking=False)
        if hashlib.sha256(prompt.encode()).hexdigest() != expected:
            raise ValueError(f"First validation input differs from Frigg: {name}")
    print("Split hashes and three prompt hashes OK. VDD_IN (W)", power_reader()())

if __name__ == "__main__":
    check()

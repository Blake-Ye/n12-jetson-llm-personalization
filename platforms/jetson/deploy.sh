#!/usr/bin/env bash
# Run from Mac. Sync only runtime source and the two evaluation splits.
set -euo pipefail
cd "$(dirname "$0")/../.."
dest=orin:projects/N12
ssh -o BatchMode=yes orin 'mkdir -p ~/projects/N12/{runtime,models,outputs,train_scripts,data/v6,orin}'
rsync -az --exclude __pycache__ Jetson/{n12_agent,tests,scripts,pyproject.toml,uv.lock} "$dest/"
rsync -az --include="*.py" --include="*.sh" --include="*.cu" --exclude="*" platforms/jetson/ "$dest/orin/"
cd platforms/workstation
rsync -azL train_scripts/{ablation,data_prep,energy_monitor,eval_sft,paper_prompts,plan}.py "$dest/train_scripts/"
rsync -az prompts "$dest/"
rsync -az data/v6/{test.jsonl,val.jsonl,manifest.json} "$dest/data/v6/"
if [[ ${1:-} != --sync-only ]]; then
  ssh orin 'cd ~/projects/N12 && bash orin/install.sh'
fi

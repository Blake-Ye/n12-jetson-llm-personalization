#!/usr/bin/env bash
# Sync only runtime source and the two evaluation splits.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Keep the board's flat orin/ layout and import paths independent of the local tree.
board=(
  platforms/jetson/service/{install,start,serve}.sh
  platforms/jetson/service/model_switch.py
  platforms/jetson/runtime/{check,guard,replay,size_load}.py
  platforms/jetson/experiments/{agent_pilot,closure_run,live_check,q8_queue}.py
  platforms/jetson/experiments/{load_probe.cu,small_q4.sh}
)
launcher=platforms/jetson/chat
agent=platforms/jetson/agent_and_chat
packages=("$agent"/{n12_agent,n12_chat})
for package in "${packages[@]}"; do
  [[ -f "$package/__init__.py" ]] || { echo "Missing package: $package" >&2; exit 1; }
done
for file in "${board[@]}" "$launcher"; do
  [[ -f "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
case "${1:-}" in
  --list) printf '%s\n' "${board[@]}"; exit 0 ;;
  --sync-only|"") ;;
  *) echo "Usage: $0 [--list|--sync-only]" >&2; exit 2 ;;
esac
# Transfer only the runtime packages and the explicitly selected evaluation inputs.
dest=orin:projects/N12
ssh -o BatchMode=yes orin 'mkdir -p ~/projects/N12/{runtime,models,outputs,train_scripts,data/v6,orin}'
rsync -az --exclude __pycache__ "${packages[@]}" "$agent"/{tests,scripts,pyproject.toml,uv.lock} "$dest/"
rsync -az "${board[@]}" "$dest/orin/"
rsync -az "$launcher" "$dest/"
cd platforms/workstation
# Follow the shared scorer and data helper symlinks so they work on the board.
rsync -azL train_scripts/{ablation,data_prep,energy_monitor,eval_sft,paper_prompts,plan}.py "$dest/train_scripts/"
rsync -az prompts "$dest/"
rsync -az ../data_generation/data/v6/{test.jsonl,val.jsonl,manifest.json} "$dest/data/v6/"
if [[ ${1:-} != --sync-only ]]; then
  ssh orin 'cd ~/projects/N12 && bash orin/install.sh'
fi

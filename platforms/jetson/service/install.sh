#!/usr/bin/env bash
# User-local installation on Orin, no system packages or power changes.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == aarch64 && -x /usr/local/cuda/bin/nvcc ]]
mkdir -p runtime models outputs
exec 9>runtime/install.lock
flock -n 9 || { echo 'Installation in progress' >&2; exit 1; }
fetch() {
  # Verify cached files as well as new downloads before using them in a run.
  local file=$1 url=$2 sha=$3
  if [[ -f "$file" ]]; then
    echo "$sha  $file" | sha256sum -c -
    return
  fi
  wget -q --show-progress --progress=dot:giga -O "$file.part" "$url"
  echo "$sha  $file.part" | sha256sum -c -
  mv "$file.part" "$file"
}
# Bootstrap a local Python environment from pinned inputs.
fetch runtime/uv.tgz https://github.com/astral-sh/uv/releases/download/0.12.1/uv-aarch64-unknown-linux-gnu.tar.gz 769d373e146692c639b5fbaae33b331c297a32e03d30448772051902df52bbf4
tar xzf runtime/uv.tgz -C runtime --strip-components=1 uv-aarch64-unknown-linux-gnu/uv
runtime/uv sync --frozen --python 3.12
.venv/bin/python -m pytest -q tests
runtime/uv pip install --target runtime/renderer jinja2==3.1.6
fetch runtime/tokenizer_config.json https://huggingface.co/Qwen/Qwen3-1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer_config.json d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
fetch models/Qwen3-1.7B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897
[[ -x runtime/build-env/bin/python ]] || runtime/uv venv runtime/build-env --python /usr/bin/python3
runtime/uv pip install --python runtime/build-env/bin/python cmake==3.31.6 ninja==1.11.1.4
export PATH="$PWD/runtime/build-env/bin:/usr/local/cuda/bin:$PATH"
rev=b671865c7bd44c8c2d4709b5f707bd55f7f612fd
if [[ ! -d runtime/llama/.git ]]; then
  git init -q runtime/llama
  git -C runtime/llama fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$rev"
  git -C runtime/llama checkout -q --detach FETCH_HEAD
fi
[[ $(git -C runtime/llama rev-parse HEAD) == "$rev" ]]
# Build only the server for the Orin GPU and limit concurrent compiler jobs.
cmake -S runtime/llama -B runtime/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_FA_ALL_QUANTS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build --target llama-server -j2

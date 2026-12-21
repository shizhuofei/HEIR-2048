#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON_BIN:-python3.12}
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "请使用 Python 3.12"'
"$python_bin" -m venv .venv
py="$PWD/.venv/bin/python"
"$py" -m pip install --no-cache-dir --upgrade pip
"$py" -m pip install --no-cache-dir -r portable/requirements.txt
"$py" -m pip check
"$py" - <<'PY'
import torch, transformers, vllm, peft, trl, math_verify, pyarrow
print("torch", torch.__version__, "CUDA", torch.version.cuda, "vLLM", vllm.__version__)
print("Transformers", transformers.__version__, "PEFT", peft.__version__, "TRL", trl.__version__)
if not torch.cuda.is_available():
    print("当前环境看不到 CUDA 设备。运行训练或评测前请检查驱动和设备可见性。")
PY

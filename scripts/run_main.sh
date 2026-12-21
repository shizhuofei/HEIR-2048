#!/usr/bin/env bash
# Train, then evaluate each model sequentially on the selected device.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/local_env.sh
case "${1:-longer}" in
  longer) sizes=(4B); methods=(heir_group_2048); protocol=target; report=(--target); log=improve_2048 ;;
  improve) sizes=(4B); methods=(heir_group); protocol=target; report=(--target); log=improve ;;
  controls) sizes=(4B); methods=(pw_opsd opsd); protocol=target; report=(--target); log=controls ;;
  reference) sizes=(4B 8B); methods=(heir opsd pw_opsd); protocol=main; report=(); log=queue ;;
  *) echo 'Expected longer, improve, controls or reference' >&2; exit 2 ;;
esac
exec 9>>"$DATA/runs/queue.lock"
case "${2:-}" in
  --wait)
    if ! flock -n 9; then
      echo "[$(date --iso-8601=seconds)] Waiting for the current queue before ${methods[*]} on GPU $CUDA_VISIBLE_DEVICES" | tee -a "$DATA/runs/$log.log"
      flock 9
    fi ;;
  "") flock -n 9 || { echo "A queue is already running in $DATA/runs"; exit 1; } ;;
  *) echo 'Only --wait is supported as a second argument' >&2; exit 2 ;;
esac
exec > >(tee -a "$DATA/runs/$log.log") 2>&1
log_event() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*"; }
trap 'log_event "Queue stopped with code $? at line $LINENO"' ERR
wait_for_capacity() {
  local free_mib disk_mib
  while true; do
    free_mib=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
    disk_mib=$(df -Pm "$DATA" | awk 'NR==2 {print $4}')
    if (( free_mib >= 38000 && disk_mib >= 1500 )); then return; fi
    log_event "Waiting for room on GPU $CUDA_VISIBLE_DEVICES ($free_mib MiB free) or $DATA ($disk_mib MiB free)"
    sleep 120
  done
}
log_event "GPU $CUDA_VISIBLE_DEVICES, data $DATA, checkpoints ${CHECKPOINT_DIR:-$TMPDIR/checkpoints}"
"$PYTHON" scripts/summarize_results.py --runs "$DATA/runs" "${report[@]}"
"$PYTHON" - "$DATA/datasets" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads((root / 'data_manifest.json').read_text())
for name, record in {**manifest['inputs'], 'train_clean.parquet': manifest['output']}.items():
    digest = hashlib.sha256()
    with (root / name).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != record['sha256']:
        raise ValueError(f"File integrity check failed for {name}")
print(manifest['cleaning'])
PY
for size in "${sizes[@]}"; do
  for method in "${methods[@]}"; do
    wait_for_capacity
    log_event "Train $size $method"
    bash scripts/train_local.sh "$method" "$size" main
    wait_for_capacity
    log_event "Evaluate $size $method ($protocol)"
    bash scripts/eval_local.sh "$method" "$size" "$protocol"
    log_event "Finished $size $method"
  done
done
log_event "All evaluations finished"

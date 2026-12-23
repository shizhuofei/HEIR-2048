"""GPU availability checks and final-adapter evaluation for the 8B launcher."""
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from scripts.summarize_results import DATASETS, PROTOCOL, read_result

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def status(work, state, **details):
    record = dict(state=state, updated_at=now(), pid=os.getpid(),
                  devices=os.environ["CUDA_VISIBLE_DEVICES"], **details)
    tmp = work / "status.json.tmp"
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(work / "status.json")
    print(f"[{record['updated_at']}] {state} {details}", flush=True)


def query(fields):
    result = subprocess.run(["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15)
    return csv.reader(result.stdout.splitlines(), skipinitialspace=True)


def gpu_snapshot(devices):
    gpus = {idx: (uuid, int(mem), int(util))
            for idx, uuid, mem, util in query("gpu=index,uuid,memory.used,utilization.gpu")
            if idx in devices}
    busy = {uuid for uuid, pid in query("compute-apps=gpu_uuid,pid") if pid}
    return {idx: dict(used_mib=mem, utilization=util, computing=uuid in busy)
            for idx, (uuid, mem, util) in gpus.items()}


def wait_idle(devices, work=None, stage=None, checks=2):
    stable = 0
    while stable < checks:
        try:
            snapshot = gpu_snapshot(devices)
            idle = all(g in snapshot and not snapshot[g]["computing"]
                       and snapshot[g]["used_mib"] <= 1024 and snapshot[g]["utilization"] <= 10
                       for g in devices)
            stable = stable + 1 if idle else 0
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            stable = 0
            snapshot = {"query_error": str(exc)}
        if work is not None:
            status(work, "waiting_for_gpus", stage=stage, stable=stable, gpus=snapshot)
        elif stable < checks:
            print(f"[{now()}] {stage} 等待 GPU {devices} {snapshot}", flush=True)
        if stable < checks:
            time.sleep(30)


def eval_command(model, run, ds, concurrency=16):
    return [sys.executable, "-u", str(ROOT / "eval/evaluate_math.py"),
            "--base_model", str(model), "--checkpoint_dir", str(run),
            "--dataset", ds, "--dataset_file", str(ROOT / "bundled/datasets" / f"{ds}.parquet"),
            "--val_n", "12", "--temperature", "1", "--top_p", "0.95", "--top_k", "-1",
            "--min_p", "0", "--presence_penalty", "0", "--seed", "42",
            "--gpu_memory_utilization", "0.90", "--tensor_parallel_size", "1",
            "--max_num_seqs", str(concurrency), "--enforce_eager",
            "--max_model_len", "40960", "--max_new_tokens", "38912", "--enable_thinking",
            "--output_file", str(run / "eval_target" / f"{ds}.json")]


def evaluate_one(model, run, ds, gpu):
    folder = run / "eval_target"
    log = folder / f"{ds}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    # Keep sampling parameters fixed on retry. Limit concurrent sequences to
    # fit even full-length generations within the 8B engine's KV cache.
    for concurrency in (16, 8):
        wait_idle([gpu], stage=ds, checks=1)
        cmd = eval_command(model, run, ds, concurrency)
        print(f"[{now()}] {ds} GPU {gpu} -> {log}", flush=True)
        with log.open("a") as out:
            print(f"[{now()}] CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}", file=out, flush=True)
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        score = read_result(run, "8B", ds, target=True)
        if result.returncode == 0 and score is not None:
            return score
        print(f"[{now()}] {ds} 退出码 {result.returncode}，评测未通过，详见 {log}", flush=True)
    raise RuntimeError(f"{ds} 评测失败，详见 {log}")


def write_report(run, scores, *, comparison=False):
    title = run.name if comparison else "HEIR-2048 最终 LoRA"
    lines = [f"# Qwen3-8B {title}", "",
             "每套 30 题，每题采样 12 次。开启思考模式，温度 1，top-p 0.95，种子 42。", "",
             "| 数据集 | Avg@12 | 截断率 |", "|---|---:|---:|"]
    total = PROTOCOL["total_solutions"]
    for ds in DATASETS:
        if ds in scores:
            score, limited = scores[ds]
            lines.append(f"| {ds.upper()} | {score:.2f}% | {limited/total:.2%} |")
        else:
            lines.append(f"| {ds.upper()} | 待测 | 待测 |")
    if len(scores) == len(DATASETS):
        macro = sum(x[0] for x in scores.values()) / len(DATASETS)
        limited = sum(x[1] for x in scores.values()) / (len(DATASETS) * total)
        lines.append(f"| Macro | {macro:.2f}% | {limited:.2%} |")
    report = run / "eval_target" / "summary.md" if comparison else run.parent / "target.md"
    tmp = report.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(report)
    return report


def evaluate_all(work, model, run, devices, *, comparison=False):
    (run / "eval_target").mkdir(exist_ok=True)
    scores = {}
    pending = []
    for ds in DATASETS:
        result = read_result(run, "8B", ds, target=True)
        if result is None:
            pending.append(ds)
        else:
            scores[ds] = result
    report = write_report(run, scores, comparison=comparison)
    # One job per GPU. Finish all three datasets even if one job fails.
    failures = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for start in range(0, len(pending), len(devices)):
            jobs = dict(zip(pending[start:start + len(devices)], devices))
            status(work, "evaluating", stage=run.name, jobs=jobs.copy(), validated=list(scores))
            futures = {pool.submit(evaluate_one, model, run, ds, gpu): ds for ds, gpu in jobs.items()}
            for future in as_completed(futures):
                ds = futures[future]
                del jobs[ds]
                try:
                    scores[ds] = future.result()
                    write_report(run, scores, comparison=comparison)
                except Exception as exc:
                    print(f"[{now()}] {ds} {exc}", flush=True)
                    failures.append(ds)
                status(work, "evaluating", stage=run.name, jobs=jobs.copy(), validated=list(scores), failed=failures)
    if failures:
        raise RuntimeError(f"未完成评测 {failures}")
    status(work, "evaluated" if comparison else "complete", stage=run.name,
           validated=list(scores), report=str(report))

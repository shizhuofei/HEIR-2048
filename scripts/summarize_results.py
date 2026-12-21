"""Collect complete, protocol-matched local evaluation results."""

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


DATASETS = ("aime24", "aime25", "hmmt25")
METHODS = {"opsd": "OPSD", "pw_opsd": "PW-OPSD", "heir": "HEIR"}
TARGET_METHODS = {
    "heir_group_2048": "HEIR（组内反馈，继承第 100 步 LoRA，生成上限 2048 tokens，续训 50 步）",
    "heir_group": "HEIR（组内反馈）",
    "pw_opsd": "PW-OPSD",
    "opsd": "OPSD",
}
PW_REFERENCE = 62.44
PROTOCOL = {
    "seed": 42, "enable_thinking": True, "temperature": 1.0, "top_p": 1.0,
    "top_k": -1, "min_p": 0, "presence_penalty": 0, "max_new_tokens": 38912,
    "lora_enabled": True, "num_problems": 30, "val_n": 12, "total_solutions": 360,
}


def read_result(run, size, dataset, *, target=False, pilot=False):
    path = run / ("eval_target" if target else "eval") / f"{dataset}.json"
    if not path.is_file():
        return None
    protocol = dict(PROTOCOL, dataset=dataset, checkpoint_dir=str(run))
    if target:
        protocol["top_p"] = 0.95
    elif pilot:
        protocol.update(enable_thinking=False, max_new_tokens=2048, num_problems=1, total_solutions=12)
    try:
        weights = run / "adapter_model.safetensors"
        if weights.exists() and weights.stat().st_mtime_ns > path.stat().st_mtime_ns:
            raise ValueError("适配器在评测后已更新")
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, expected in protocol.items():
            if data[key] != expected:
                raise ValueError(f"{key} 不符合评测设置")
        parameters = data.get("run_parameters")
        if parameters is not None and parameters["max_model_len"] != (3072 if pilot else 40960):
            raise ValueError("上下文窗口不符合评测设置")
        if data.get("dataset_file") and Path(data["dataset_file"]).name != f"{dataset}.parquet":
            raise ValueError("数据文件与评测集不匹配")
        if Path(data["base_model"]).name != f"Qwen3-{size}":
            raise ValueError("基座模型不匹配")
        rows = data["results"]
        problems = {row["problem"].strip() for row in rows}
        if len(rows) != protocol["num_problems"] or len(problems) != len(rows) or "" in problems:
            raise ValueError("题目数量不符、为空或有重复")

        correct = limited = 0
        for row in rows:
            generations = row["generations"]
            if len(generations) != 12 or row["val_n"] != 12:
                raise ValueError("单题采样数量不符")
            for item in generations:
                if type(item["correct"]) is not bool or item["finish_reason"] not in ("stop", "length"):
                    raise ValueError("生成或判分不完整")
                limited += item["finish_reason"] == "length"
            count = sum(item["correct"] for item in generations)
            if row["num_correct"] != count:
                raise ValueError("单题正确数与逐条判分不一致")
            correct += count
        score = correct / protocol["total_solutions"] * 100
        if data["average_at_n"] != correct or not math.isclose(data["average_at_n_pct"], score):
            raise ValueError("Avg@12 与逐条判分不一致")
        return score, limited
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"跳过 {path}，{exc}", file=sys.stderr)
        return None


def summarize(runs, *, target=False):
    runs = runs.resolve()
    if target:
        lines = [
            "# Qwen3-4B 组内反馈实验（Avg@12，%）", "",
            "每套 30 题，每题采样 12 次，开启思考模式，温度为 1，top-p 为 0.95，随机种子为 42。",
            f"表中差值均为该行未舍入的 Macro 减去对应参照，单位为百分点。老师主表中的 PW-OPSD "
            f"{PW_REFERENCE:.2f} 是跨来源参考值。本地 PW-OPSD 使用相同评测设置。",
            "三套结果齐全才计算 Macro。缺失或未通过校验的结果标为待测。截断率为触及长度上限的回答占比。", "",
            "| 基座模型 | 方法 | AIME24 | AIME25 | HMMT25 | Macro | 截断率 | Δ 主表 PW-OPSD | Δ 本地 PW-OPSD |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "# Qwen3 主实验同协议实测（Avg@12，%）", "",
            "仅汇总本地正式评测。文献分数与试跑结果均不计入。缺失或未通过校验的单项标为待测。",
            "每套 30 题，每题采样 12 次，开启思考模式，温度与 top-p 均为 1，随机种子为 42。",
            "三套齐全后计算未舍入分数的算术平均值 Macro。截断率为触及长度上限的回答占比。", "",
            "| 基座模型 | 方法 | AIME24 | AIME25 | HMMT25 | Macro | 截断率 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    methods = TARGET_METHODS if target else METHODS
    sizes = ("4B",) if target else ("4B", "8B")
    for size in sizes:
        rows = {}
        for method in methods:
            run = runs / f"main_{size}_{method}"
            values = [read_result(run, size, dataset, target=target) for dataset in DATASETS]
            cells = [f"{v[0]:.2f}" if v else "待测" for v in values]
            macro = None
            if all(values):
                macro = sum(score for score, _ in values) / len(values)
                limited = sum(n for _, n in values) / (PROTOCOL["total_solutions"] * len(values))
                cells.extend([f"{macro:.2f}", f"{limited:.2%}"])
            else:
                cells.extend(["待测", "待测"])
            rows[method] = macro, cells
        for method, label in methods.items():
            if target and (runs / f"main_{size}_{method}" / "eval_target" / ".archived").is_file():
                continue
            macro, cells = rows[method]
            if target:
                for reference in (PW_REFERENCE, rows["pw_opsd"][0]):
                    cells.append(f"{macro - reference:+.2f}" if macro is not None and reference is not None else "待测")
            lines.append(f"| Qwen3-{size} | {label} | " + " | ".join(cells) + " |")
    output = runs / ("target.md" if target else "results.md")
    with NamedTemporaryFile("w", encoding="utf-8", dir=runs, delete=False) as tmp:
        tmp.write("\n".join(lines) + "\n")
    Path(tmp.name).replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--target", action="store_true", help="Use only Qwen3-4B eval_target results")
    modes.add_argument("--pilot", action="store_true", help="Check a single pilot evaluation")
    parser.add_argument("--check", nargs=3, metavar=("SIZE", "METHOD", "DATASET"),
                        help="Validate one result and exit without writing a report")
    args = parser.parse_args()
    if args.check:
        size, method, dataset = args.check
        if args.target and (size != "4B" or method not in TARGET_METHODS):
            parser.error(f"target supports 4B methods {', '.join(TARGET_METHODS)}")
        if size not in ("4B", "8B") or method not in (METHODS | TARGET_METHODS) or dataset not in DATASETS:
            parser.error("unknown evaluation configuration")
        prefix = "pilot" if args.pilot else "main"
        run = args.runs.resolve() / f"{prefix}_{size}_{method}"
        result = read_result(run, size, dataset, target=args.target, pilot=args.pilot)
        sys.exit(1 if result is None else 0)
    if args.pilot:
        parser.error("--pilot requires --check")
    print(summarize(args.runs, target=args.target))

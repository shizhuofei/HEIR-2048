"""Run the recorded HEIR-2048 commands on Qwen3-8B using torchrun."""
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.queue_8b import DATASETS, eval_command, evaluate_all, status, wait_idle

ROOT = Path(__file__).resolve().parents[1]
STAGES = (("step100", "main_8B_heir_group"), ("final", "main_8B_heir_group_2048"))
PW_STAGES = (("step100", "main_8B_pw_opsd"), ("final", "main_8B_pw_opsd_2048"))
DIFFICULTY_STAGES = (("step100", "main_8B_heir_difficulty"), ("final", "main_8B_heir_difficulty_2048"))
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")


def build_command(stage, nproc, model, work, smoke=False, *, pw=False, difficulty=False):
    # Read the archived argument lists as data. Never evaluate them in a shell.
    if pw and difficulty:
        raise ValueError("PW-only and winner difficulty modes are mutually exclusive")
    stages = PW_STAGES if pw else STAGES
    if difficulty:
        stages = DIFFICULTY_STAGES
    name, tag = stages[stage]
    args = shlex.split((ROOT / "reference" / f"{name}_command.txt").read_text())
    if args[:3] != ["$PYTHON", "-u", "opsd_train.py"]:
        raise ValueError("Unexpected reference command")
    args = args[3:]

    def replace(flag, value):
        args[args.index(flag) + 1] = str(value)

    # Both train_local.sh versions specify 2 examples and 0.06 for 8B.
    # The tested 2 x 2048 continuation also fits the H800's memory budget.
    micro = 2
    total = 4 * nproc if smoke else 32
    if total % (micro * nproc):
        raise ValueError("GPU 数量和每卡微批无法整除全局批量。")
    replace("--model_name_or_path", model)
    replace("--train_file", ROOT / "bundled/datasets/train_clean.parquet")
    replace("--output_dir", work / "runs")
    replace("--run_config", tag)
    replace("--checkpoint_root", work / "checkpoints" / tag)
    replace("--jsd_token_clip", "0.06")
    replace("--per_device_train_batch_size", micro)
    replace("--gradient_accumulation_steps", total // (micro * nproc))
    replace("--vllm_gpu_memory_utilization", 0.33)
    if pw:
        start = args.index("--use_cr_opsd")
        stop = args.index("--cr_opsd_use_winner_as_student") + 2
        args[start:stop] = ["--use_pw_opsd", "--group_size", "1"]
    if difficulty:
        args[args.index("--use_heir_group")] = "--use_heir_difficulty"
        replace("--cr_opsd_use_winner_as_student", "true")
    if stage:
        replace("--initial_adapter_path", work / "runs" / stages[0][1])
    if smoke:
        replace("--max_steps", 1)
        if stage:
            replace("--train_sample_offset", total)
    if any("$" in arg for arg in args):
        raise ValueError("Unresolved variable in reference command")
    args += ["--ddp_find_unused_parameters", "false", "--ddp_broadcast_buffers", "false"]
    return [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
            "--nproc_per_node", str(nproc), str(ROOT / "scripts/ddp_8b.py"), name, *args]


def has_files(directory, names):
    return all((directory / name).is_file() and (directory / name).stat().st_size for name in names)


def adapter_ready(directory, step, model):
    if not has_files(directory, ADAPTER_FILES):
        return False
    state = json.loads((directory / "trainer_state.json").read_text())
    config = json.loads((directory / "adapter_config.json").read_text())
    if state.get("global_step") != step or config.get("base_model_name_or_path") != model:
        raise ValueError(f"步数或基座不匹配，请检查 {directory}")
    return True


def run_stage(cmd, run, smoke, before_launch=None):
    run.mkdir(parents=True, exist_ok=True)
    target = int(cmd[cmd.index("--max_steps") + 1])
    model = cmd[cmd.index("--model_name_or_path") + 1]
    command_file = run / "command.txt"
    if command_file.exists():
        old = shlex.split(command_file.read_text())
        if "--resume_from_checkpoint" in old:
            old = old[:old.index("--resume_from_checkpoint")]
        if old != cmd:
            raise ValueError(f"已有实验与本次参数不同，请为新实验另设 WORK_ROOT。原命令见 {command_file}")
    if adapter_ready(run, target, model):
        print(f"已完成 {run}")
        return
    checkpoints = Path(cmd[cmd.index("--checkpoint_root") + 1])
    checkpoints.mkdir(parents=True, exist_ok=True)
    # The last checkpoint may have landed just before an interrupted export.
    # Resuming it via Trainer can perform an extra optimizer step.
    final = checkpoints / f"checkpoint-{target}"
    if adapter_ready(final, target, model):
        for name in ADAPTER_FILES:
            tmp = run / (name + ".tmp")
            shutil.copyfile(final / name, tmp)
            tmp.replace(run / name)
        print(f"已从 {final} 恢复本阶段 LoRA")
        return
    if not smoke:
        nproc = int(cmd[cmd.index("--nproc_per_node") + 1])
        rng = ["rng_state.pth"] if nproc == 1 else [f"rng_state_{i}.pth" for i in range(nproc)]
        for step in range(target - 25, 0, -25):
            candidate = checkpoints / f"checkpoint-{step}"
            if adapter_ready(candidate, step, model) and has_files(candidate, ["optimizer.pt", "scheduler.pt", *rng]):
                cmd = [*cmd, "--resume_from_checkpoint", str(candidate)]
                break
    if before_launch:
        before_launch(run.name)
    command_file.write_text(shlex.join(cmd) + "\n")
    print(shlex.join(cmd))
    with (run / "train.log").open("ab") as log, subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as process:
        for line in process.stdout:
            sys.stdout.buffer.write(line)
            log.write(line)
            log.flush()
    if process.returncode:
        raise SystemExit(process.returncode)
    if not adapter_ready(run, target, model):
        raise RuntimeError(f"训练结束但缺少完整 LoRA，检查 {run}")


def verify(model):
    subprocess.run(["bash", "run_2048.sh", "verify"], cwd=ROOT, check=True)
    print(f"校验本地基座 {model}")
    subprocess.run(["sha256sum", "--quiet", "--check", ROOT / "portable/qwen3-8b.sha256"],
                   cwd=model, check=True)


def main(mode):
    difficulty = mode.startswith("difficulty-")
    mode = mode.removeprefix("difficulty-")
    if mode not in ("plan", "queue", "train", "eval", "smoke"):
        sys.exit("Unknown launch mode")
    smoke = mode == "smoke"
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    nproc = len(devices)
    if len(set(map(int, devices))) != nproc or (mode not in ("smoke", "eval") and nproc not in (1, 2, 4)):
        sys.exit("请指定不同的 GPU。正式训练支持 1、2、4 卡。")
    model = Path(os.environ["MODEL_ROOT"]) / "Qwen3-8B"
    stages = DIFFICULTY_STAGES if difficulty else STAGES
    if difficulty:
        folder = "difficulty8b-smoke" if smoke else "difficulty8b"
    else:
        folder = "smoke8b" if smoke else "train8b"
    work = Path(os.environ["WORK_ROOT"]) / folder
    final = work / "runs" / stages[-1][1]
    evaluate = not difficulty or mode == "eval" or os.environ.get("EVAL_AFTER_TRAIN", "1") != "0"
    eval_devices = devices[:3] if difficulty else devices
    commands = [] if mode == "eval" else [
        build_command(i, nproc, model, work, smoke, difficulty=difficulty) for i in range(2)
    ]
    if mode == "plan":
        for cmd in commands:
            print(shlex.join(cmd))
        if evaluate:
            for i, ds in enumerate(DATASETS):
                gpu = eval_devices[i % len(eval_devices)]
                print(f"CUDA_VISIBLE_DEVICES={gpu} " + shlex.join(eval_command(model, final, ds)))
        return

    def before_launch(stage):
        if mode == "queue":
            wait_idle(devices, work, stage)
        status(work, "training", stage=stage)

    work.mkdir(parents=True, exist_ok=True)
    with (work / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status(work, "verifying", mode=mode)
            verify(model)
            for cmd, (_, tag) in zip(commands, stages):
                run_stage(cmd, work / "runs" / tag, smoke, before_launch)
            if smoke:
                status(work, "smoke_complete")
            else:
                if not adapter_ready(final, 50, str(model)):
                    raise RuntimeError(f"缺少第二阶段的完整 LoRA {final}")
                if evaluate:
                    evaluate_all(work, model, final, eval_devices)
                else:
                    status(work, "trained", stage=final.name)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            status(work, "failed", error=repr(exc))
            raise
    print(f"实验目录 {work / 'runs'}")


if __name__ == "__main__":
    main(sys.argv[1])

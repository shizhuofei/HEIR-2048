"""Validate local artifacts and prepare an isolated working tree for each mode."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundled"
DATA = Path(os.environ["DATA"])
BASE = Path(os.environ["MODEL_ROOT"]) / "Qwen3-4B"
MODEL = json.loads((ROOT / "portable/qwen3-4b.json").read_text())
ADAPTERS = {
    "continue": ("step100", "main_4B_heir_group", 100),
    "eval": ("final", "main_4B_heir_group_2048", 50),
}


def verify(path, expected):
    if not path.is_file():
        sys.exit(f"缺少文件 {path}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        sys.exit(f"文件校验失败 {path}，请核对文件版本或重新下载。")


def prepare_base():
    files = MODEL["sha256"]
    if any(not (BASE / name).is_file() for name in files):
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}:
            sys.exit(f"离线模式下找不到完整的基座模型 {BASE}，请设置 MODEL_ROOT 指向模型父目录。")
        from huggingface_hub import snapshot_download

        # Never replace existing files with unknown contents in a shared model folder.
        for name, digest in files.items():
            if (BASE / name).exists():
                verify(BASE / name, digest)
        print(f"下载 {MODEL['repo_id']} 到 {BASE}", flush=True)
        snapshot_download(repo_id=MODEL["repo_id"], revision=MODEL["revision"],
                          local_dir=str(BASE), allow_patterns=list(files))
    print(f"校验基座模型 {BASE}", flush=True)
    for name, digest in files.items():
        verify(BASE / name, digest)


def link(source, dest):
    if dest.is_symlink() or dest.exists():
        if dest.resolve() != source.resolve():
            sys.exit(f"已存在另一份输入 {dest}，请设置新的 WORK_ROOT。")
    else:
        dest.symlink_to(source, target_is_directory=source.is_dir())


def import_adapter(folder, tag, steps):
    source = BUNDLE / folder
    run = DATA / "runs" / tag
    run.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "adapter_config.json").read_text())
    state = json.loads((source / "trainer_state.json").read_text())
    if config["r"] != 64 or config["lora_alpha"] != 128 or state["global_step"] != steps:
        sys.exit(f"LoRA 参数或训练步数不匹配 {source}")
    config["base_model_name_or_path"] = str(BASE)
    dst = run / "adapter_config.json"
    if dst.exists():
        if json.loads(dst.read_text()) != config:
            sys.exit(f"LoRA 配置与当前路径不符 {dst}，请设置新的 WORK_ROOT。")
    else:
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(dst)
    for name in ("adapter_model.safetensors", "trainer_state.json"):
        link(source / name, run / name)
    print(f"已载入 {folder} 的路径配置，阶段内步数 {steps}，目录 {run}")


def main(mode):
    sums_file = ROOT / "SHA256SUMS"
    if not sums_file.is_file():
        sys.exit("请在解压后的 HEIR-2048 目录中运行。")
    sums = dict(line.split("  ", 1)[::-1] for line in sums_file.read_text().splitlines())
    folders = ["datasets"]
    adapter = ADAPTERS.get(mode)
    if adapter:
        if not (BUNDLE / adapter[0]).is_dir():
            sys.exit(f"{mode} 需要附带 LoRA 的完整包。轻量包可运行 full 或 controls。")
        folders.append(adapter[0])
    for name, digest in sums.items():
        if any(name.startswith(f"bundled/{folder}/") for folder in folders):
            verify(ROOT / name, digest)
    prepare_base()
    link(BUNDLE / "datasets", DATA / "datasets")
    if adapter:
        import_adapter(*adapter)
    # The 1024-token model is only a training input. Never evaluate it.
    archived = DATA / "runs/main_4B_heir_group/eval_target/.archived"
    archived.parent.mkdir(parents=True, exist_ok=True)
    if not archived.exists():
        archived.touch()
    print(f"{mode} 准备完毕，工作目录 {DATA}")


if __name__ == "__main__":
    main(sys.argv[1])

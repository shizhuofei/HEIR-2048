# HEIR-2048

## Qwen3-8B 单条 Winner、PW 和组内难度反馈

在装有 PyTorch、Transformers、TRL、vLLM 和 math-verify 的训练环境中设置 `PYTHON` 与 `MODEL_ROOT`。默认分别使用仓库内的 `.venv/bin/python` 和 `models` 目录。基座目录应为 `$MODEL_ROOT/Qwen3-8B`，模型文件须与 `portable/qwen3-8b.sha256` 一致。

```bash
export CUDA_VISIBLE_DEVICES=3,4,5,6
bash run_difficulty_8b.sh plan
bash run_difficulty_8b.sh queue
```

- `queue` 等所有指定 GPU 空闲后训练，`train` 直接训练。每题采样 4 条，只沿最短的已验证正确解蒸馏。无正确解时沿第一条蒸馏，使用数据集参考解。Winner 只有在长度严格小于参考解的 95% 时才同时作为教师提示。
- 先计算每条回答按有效长度平均的 PW 加权前向 KL，词表分项上限为 0.06。有 Winner 时组权重为 `1 + 0.5 × 明确错误数 / 3`，其余组为 1。截断或无法判分的回答不计为错误。每次优化按全部卡、全部累积微批的有效组权重之和归一化，空回答不计入分母。该实现使用 Transformers 的梯度累积和普通 DDP，在梯度裁剪前归一化。
- 从基座开始训练 100 步，上限 1024，学习率 5e-6。第 2 阶段加载本次第 100 步 LoRA，另取 1600 道题，续训 50 步，上限 2048，学习率 2e-6。两阶段均用根目录训练器，seed 42，全局 batch 32，固定教师。每 25 步保存断点。
- 默认保存到 `work/difficulty8b`。查看 `status.json` 和 `runs/main_8B_heir_difficulty{,_2048}/train.log`。每组记录判分、停止情况、候选长度、学生和提示索引及权重。训练日志中的 `winner_as_student_rate` 统计换到非首条候选的比例。另有 `upweighted_rate` 及 `mean_group_weight` 记录加权比例和平均权重。
- 训练结束后，前 3 张卡分别评测 AIME24、AIME25、HMMT25。每题采样 12 次，开启思考，生成上限 38912，汇总至 `runs/target.md`。可用 `EVAL_AFTER_TRAIN=0` 关闭自动评测，`eval` 可单独评测最终 LoRA。`smoke` 在独立目录中每阶段跑一步。

## Qwen3-4B 改进版 HEIR 实验

## 从 GitHub 下载

- **从头训练或跑对照组**可直接克隆本仓库，已附训练及评测数据。进入项目目录后依次运行 `bash run_2048.sh verify`、`bash portable/setup.sh` 和 `CUDA_VISIBLE_DEVICES=0 bash run_2048.sh full`。对照组将最后的 `full` 换为 `controls`。
- **直接评测或从第 100 步继续训练**请到 [Releases](https://github.com/shizhuofei/HEIR-2048/releases/latest) 下载 `HEIR-2048-full.zip`，单独解压后按下文运行。两份 LoRA 随完整包发布。GitHub 自动生成的 Source code 及轻量包只包含源码和数据。
- 拥有仓库访问权限且已登录 GitHub CLI 时，也可在空目录运行 `gh release download v1.0.0 -R shizhuofei/HEIR-2048 -p HEIR-2048-full.zip`。

本包包含组内反馈训练、LoRA 续训、OPSD 与 PW-OPSD 对照、数学题评测、数据处理、结果汇总及测试代码。两个压缩包二选一，请解压到空目录。完整包附带两份实际训练的 LoRA。轻量包保留相同代码和处理好的数据，可从头训练。两者都不含基座权重、旧评测输出、旧优化器状态或 Python 虚拟环境。

## 在新服务器开始

建议用 Linux x86_64、glibc 2.31 或更高、Python 3.12（含 venv）、支持 CUDA 12.8 的 NVIDIA 驱动和单张 80 GB GPU。原机为 A800 80 GB。需有 bash、flock、nvidia-smi、sha256sum、realpath 和 unzip。请为依赖、模型、checkpoint、缓存和评测输出预留足够空间，建议至少 50 GB。新环境安装依赖及首次下载模型需要联网。

```bash
unzip HEIR-2048-full.zip
cd HEIR-2048
bash run_2048.sh verify
bash portable/setup.sh
export CUDA_VISIBLE_DEVICES=0
bash run_2048.sh eval aime24
```

如使用轻量包，把文件名换为 HEIR-2048-code.zip，最后一行换为 bash run_2048.sh full。verify 校验解压文件，成功时不输出内容。默认安装到项目内 .venv。若 python3.12 不在 PATH，可用 PYTHON_BIN=/path/to/python3.12 bash portable/setup.sh。已有兼容环境时，直接 export PYTHON=/absolute/path/to/python 即可跳过安装。

默认基座目录为 models/Qwen3-4B。首次运行会从 Hugging Face 下载约 8.06 GB，并按 portable/qwen3-4b.json 核对固定版本和文件哈希。已有同版模型时，例如模型目录为 /srv/models/Qwen3-4B，在运行前设置以下环境变量。MODEL_ROOT 指向父目录，目录名区分大小写。

```bash
export MODEL_ROOT=/srv/models
export HF_HUB_OFFLINE=1
```

只在本地文件齐全时设置 HF_HUB_OFFLINE。也可以将其他名称的模型目录软链接到 models/Qwen3-4B。若想先在联网机下载并检查模型和数据，可运行 bash run_2048.sh prepare full，再把 models/Qwen3-4B 整个目录复制到目标机。prepare 不启动训练或评测，不需要 GPU。

## 选择一个入口

| 命令 | 行为 | 所需压缩包 |
|---|---|---|
| bash run_2048.sh eval | 直接用附带的最终 LoRA 评测三套题，无训练 | 完整 |
| bash run_2048.sh continue | 从附带的第 100 步 LoRA 开始，按 2048 上限重新训练 50 步，再评测新结果 | 完整 |
| bash run_2048.sh full | 从 Qwen3-4B 训练 100 步，再以 2048 上限续训 50 步，只评测第二阶段 | 任一 |
| bash run_2048.sh controls | 依次训练并评测 OPSD 和 PW-OPSD，各 100 步，使用原对照组参数 | 任一 |

默认按 aime24、aime25、hmmt25 顺序评测。命令末尾可追加一个或多个数据集，例 bash run_2048.sh continue aime24 aime25。仅训练可用 EVAL_AFTER_TRAIN=0 bash run_2048.sh continue。之后运行 bash run_2048.sh continue，脚本会跳过该模式已完成的训练并评测新 LoRA。eval 始终指向附带的最终 LoRA。

每个进程只传一个 GPU 编号。多张空闲卡可以在同一个解压目录里分开评测，例如以下三条命令分别在不同终端执行，保持 WORK_ROOT 与 MODEL_ROOT 相同。

```bash
CUDA_VISIBLE_DEVICES=0 bash run_2048.sh eval aime24
CUDA_VISIBLE_DEVICES=1 bash run_2048.sh eval aime25
CUDA_VISIBLE_DEVICES=2 EVAL_GPU_MEMORY=0.58 bash run_2048.sh eval hmmt25
```

默认训练时 vLLM 显存比例为 0.18。评测时默认为 0.38，等待至少 38000 MiB 空闲显存。指定 EVAL_GPU_MEMORY 后，等待阈值为显存总量乘该比例加 6500 MiB。原机 HMMT25 使用 0.58。不同卡型、并行调度、显存比例和依赖版本可能导致采样结果变化。较小显存的 GPU 未验证。

## 实验设置与输出

- 组大小 4，使用 math-verify 判分，组内反馈强度 0.5，长度边际 0.05。固定教师，LoRA r=64、alpha=128。种子和数据种子均为 42。训练温度 1.1、top-p 0.95、top-k 20。
- 首阶段使用 reference/step100 下实跑时保存的源码，训练生成上限 1024，100 次更新，每卡微批 4、梯度累积 8、学习率 5e-6。此阶段仅提供训练起点，不跑旧版评测。
- 第二阶段使用根目录源码，加载首阶段 LoRA，重新初始化优化器和线性学习率调度器。跳过已采样的 3200 个训练样本，再取 1600 个，生成上限 2048，50 次更新，微批 2、梯度累积 16、学习率 2e-6。最终 trainer_state.json 的 global_step 为阶段内步数 50。
- 评测使用思考模式、上下文 40960、最多生成 38912 tokens、温度 1、top-p 0.95、top-k -1、seed 42。每套 30 题，每题 12 次采样。Avg@12 为 360 个回答中的正确率。Macro 为三套未舍入百分数的平均值。评测时的长度上限独立于训练。
- 每种模式输出在 work/<模式>/runs/。target.md 是本模式的汇总表，仅对校验通过的结果计分。main_4B_heir_group_2048/eval_target/ 下有各数据集的 JSON 和日志。新训练的 command.txt、train.log 和 LoRA 保存在相应训练目录。对照组与改进版默认分目录，比较时分别查看各自的 target.md。
- 同一模式重复执行会跳过已完成的训练与有效评测。训练每 25 步保存一次断点，优先恢复最近可用的本阶段 checkpoint。重新做独立实验请设置新的目录，如 WORK_ROOT=/srv/exp02 bash run_2048.sh full。工作目录会引用解压目录下的输入文件，请保留原目录。基座路径写入工作目录的 LoRA 配置，不修改打包的权重。
- 如系统临时目录过小，可先设置 export XDG_RUNTIME_DIR="$PWD/runtime" 并创建该目录。原训练脚本会在其子目录下放置临时文件和缓存。

## 文件说明与验证

- heir_group.py 定义组内反馈。opsd_trainer.py、opsd_train.py、opsd_gold_config.py、data_collator.py 和 vllm_compat.py 为训练相关代码。pw_opsd.py 含对照方法与来源说明。eval/evaluate_math.py 负责生成、判分与结果保存，scripts/summarize_results.py 汇总结果。
- reference/origin.json 记录仓库基线、参考实现、原机版本和设备。reference 下的两个 command.txt 文件记录实跑参数，其中原服务器路径已替换成变量。scripts/run_main.sh 是原机队列脚本，校验原始训练分片。迁移后请用根目录 run_2048.sh，它直接调用训练和评测脚本。
- bundled/datasets 包含 29434 条清洗后的训练数据、试跑数据与三套评测数据。data_manifest.json 记录原始数据来源、版本、去重和哈希。可选命令 .venv/bin/python scripts/prepare_data.py --data-dir rebuilt 从固定来源重新处理原始分片。正常运行无需再下载数据。
- 完整包的 bundled/step100 和 bundled/final 各包含 adapter_model.safetensors、adapter_config.json 和 trainer_state.json。不要把两个阶段的文件混合使用。
- 可先执行 bash run_2048.sh prepare continue 只准备续训输入，或使用下面的 CPU 测试检查代码。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v
```

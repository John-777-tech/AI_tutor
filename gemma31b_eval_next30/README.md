# Gemma 31B：30 个 transcript 的完整真人历史评测

本目录是可转交给同事的评测包：按截图第 34–63 行选取 30 个 transcript，
共 753 个逐轮评测样本。Gemma 31B ICL 与 Gemma 31B SFT 各生成 753 条回答。

**先从项目负责人处私下取得 30 份原始 Excel。** 本目录提供 policy、Tick 材料和评测脚本。
Gemma 基础模型需要单独下载，SFT 还需要另行取得训练后的 adapter 权重。adapter 的大小及校验值
尚未从服务器读取，详见 [model_artifacts.json](model_artifacts.json) 和
[adapters/STATUS.json](adapters/STATUS.json)。没有 adapter 时可先运行 ICL 条件。

## 模型输入与 policy

`policy.py` 中的 `V3_SYSTEM_PROMPT` 是固定的教学 policy。历史上使用的 “ICL” 标签
在这里指 **V3 prompt-only** 条件，没有额外 few-shot demonstrations。
`tick_materials.json` 提供对应课程 Tick 的材料。每个生成请求按以下顺序构造：

```text
System = V3 policy + 当前 Tick 材料
此前从开头开始的所有 Human Demonstrator / Student turns
当前 Student n
→ 生成当前 AI response n
```

当前的真人 `Human Demonstrator response n` 只作为对照，绝不传入该轮生成请求。
下一轮仍使用原始真人历史，不把刚生成的 AI 回答放入历史。这是 teacher-forced
逐轮比较。最终拼接的 Student–AI transcript 用于查看和打分，后面的学生发言原本
是在回应真人，并非实际与 AI 进行的新对话。

两种条件使用相同的 policy、课程材料、真人上下文和解码设置。
ICL 只加载基础模型；SFT 在同一基础模型上加载训练好的 adapter。
本包沿用原协议：同一说话人的连续有效行合并，非 S/D 或空内容行不进入生成历史。
不删除已合并的真实口头语和简短应答，不截断历史，不对输出做开头填充词清理。
每条回答的原始输出、token 数和达到输出上限的标记均保留。

## 文件

- `data/transcripts/`：在本机解压后放入 30 份原始 Excel 的目录。脚本会逐个校验 SHA-256。
- `selection.json`：截图第 34–63 行的顺序，最后一份保留文件名中的 `(1)`。
- `source_manifest.json`：来源文件、大小、逐文件样本数与校验值。
- `sft_split.json`：原 SFT 的 25 个有效 train transcript 和 5 个 validation transcript。
- `prepare_inputs.py`：从原始 Excel 重建完整真人历史和每轮输入，生成全部 753 个样本及 6 个 shard。
- `generate.py`：运行 ICL、SFT 或两者，逐条保存，支持断点续跑。
- `export_excel.py`：核对完整性与输入一致性，导出 Student–AI transcript 和逐轮比较 Excel。
- `run_slurm.sbatch`：可选的 Cambridge Ampere 提交脚本，最多同时占用 2 个 GPU。
- `fetch_adapter.sh`、`adapter_inventory.py`、`publish_adapter_release.sh`：服务器恢复后取回、检查并发布 adapter 的辅助脚本。

原始 transcript、生成的逐轮输入及评测输出请存放在本机或项目获准的存储位置。

## 1. 准备输入

用 Python 3.11 或更新版本。先在本目录解压项目负责人私下提供的 ZIP，把 30 份 `.xlsx` 文件放到 `data/transcripts/`，并保留原文件名。也可以用 `python prepare_inputs.py --source-dir /path/to/transcripts` 指定解压目录。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_inputs.py
```

应得到 `30 transcripts, 753 matched turns, 1,506 expected responses`。
生成文件位于 `inputs/`。脚本检查来源文件校验值、训练/验证文件名重叠及逐文件样本数。
原始本机准备流程也已确认这 30 个 transcript 与 SFT 数据无整段内容重叠；
这份原始审计结果保留在 `source_manifest.json`，不假称本包包含所有 SFT 训练文件。

## 2. 准备模型和运行环境

基础模型及 revision 记录在 `model_artifacts.json`。先按该模型的访问要求和许可证
取得基础权重，再把 `MODEL_PATH` 指向本机模型目录。本仓库不附带 31B 基础模型。
建议复用原来的大模型 GPU 环境和 A100 80GB 同等级显存配置。

`requirements-inference.txt` 的版本来自原实验的环境安装脚本；这次尚未能从服务器
重新提取完整的环境 freeze。先检查这些版本在同事的运行环境是否可用；如安装失败，
应使用支持该模型架构的原环境，不要无记录地换成另一个模型或 adapter。

```bash
python -m pip install -r requirements-inference.txt
export MODEL_PATH=/path/to/gemma-4-31B-it
export ADAPTER_PATH=/path/to/final_adapter
mkdir -p results exports
```

adapter 必须同时包含 `adapter_config.json` 和 `adapter_model.safetensors`。
记录的 checkpoint 为 `gemma4-response-only-41946735/final_adapter`；能重新访问
服务器后，需确认它仍是要交付的版本，并核对其权重大小与 SHA-256。

## 3. 生成 ICL 和 SFT 回答

两种条件都运行：

```bash
python generate.py \
  --case-manifest inputs/case_manifest.jsonl \
  --model-path "$MODEL_PATH" \
  --adapter "$ADAPTER_PATH" \
  --condition both \
  --output results/both.json
```

ICL 不需要 adapter，可先独立运行：

```bash
python generate.py \
  --case-manifest inputs/case_manifest.jsonl \
  --model-path "$MODEL_PATH" \
  --condition icl \
  --output results/icl.json
```

单独补跑 SFT 时用 `--condition sft --adapter "$ADAPTER_PATH" --output results/sft.json`。
不同 condition 使用不同输出文件。同一输出路径重复执行原命令会跳过已成功的回答，
重试失败的记录。更换模型、adapter、输入或解码参数时必须使用新的输出路径。

默认 greedy decoding、关闭 thinking、最多 256 个新 token，输入上限 32768 token。
超长输入会明确报错，不会静默删掉较早的真人对话。达到输出 token 上限的记录会标记，
后续评分时应检查其是否被截断。

可先只检查输入和参数而不加载模型：在上述命令后加 `--validate-only`。
这只能证明本地输入结构通过校验，不能证明 GPU 推理或 adapter 可用。

## 4. 导出 Excel

同时跑完两种条件后：

```bash
python export_excel.py --results results/both.json --output-dir exports
```

如果 ICL 和 SFT 分开运行：

```bash
python export_excel.py --results results/icl.json results/sft.json --output-dir exports
```

输出：

- `gemma31b_icl_ai_transcripts.xlsx`：每个 transcript 一个工作表，依次为 Student n、ICL response n。
- `gemma31b_sft_ai_transcripts.xlsx`：每个 transcript 一个工作表，依次为 Student n、SFT response n。
- `gemma31b_turn_comparison.xlsx`：同一行并排保存 Student、Human reference、ICL response、SFT response 与完整真人历史。
- `aligned_results.json`：保留完整逐轮输入、模型输出、来源和运行参数，供评分平台或后续偏好数据整理。

只导出 ICL 时使用：

```bash
python export_excel.py --results results/icl.json --condition prompt_only --output-dir exports/icl
```

导出前会拒绝缺失、失败、输入不一致、模型版本冲突或历史被截断的结果。
结果尚未生成时，不会制作带占位 AI 回答的完成版 Excel。

## 可选：在 Cambridge Slurm 上分 6 组运行

修改 `run_slurm.sbatch` 中的 account/partition/qos 以符合实际权限。
如集群需要 module，先加载原实验的 module/环境，再提交。

```bash
mkdir -p logs results
export PYTHON_BIN=/path/to/model-environment/bin/python
export CONDITION=both
sbatch --export=ALL run_slurm.sbatch
```

每组包含连续 5 个 transcript，依次覆盖全部 30 个。
全部完成后：

```bash
python export_excel.py --results results/both_shard_*.json --output-dir exports
```

## 取得和发布 adapter

2026-12-14 的服务器实测显示 RDS 存储不可访问，登录公告列出的维护期为
12 月 7–22 日。2026-12-16 的重试需要重新进行服务器认证。因此本包没有 adapter
权重，也没有声称其实际大小或校验值已知。存储恢复且获授权登录后再执行：

```bash
bash fetch_adapter.sh
```

该操作只从指定的原 checkpoint 取文件。不要把服务器密码、TOTP 或 token 提交到 Git。
取得后，可在已登录 GitHub CLI 的环境运行：

```bash
bash publish_adapter_release.sh adapters/gemma31b_sft
```

该辅助命令会创建一个 GitHub Release，上传 adapter 压缩包和大小/校验值清单。
运行前应确认这份 checkpoint 正是要共享的版本。现在仓库中仅有缺失状态记录，
没有创建任何声称包含权重的 Release 或 LFS 占位文件。

如果这 30 个 transcript 的评分后续用于 DPO 训练，它们应归入偏好数据池；
DPO 的最终评测应另留未参与训练和调参的 transcript。

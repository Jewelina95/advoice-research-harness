# ADvoice 本地实验

本目录的 Train.command 和 FinalTest.command 配套使用。每轮只有一个明确选定的队列。无需另外应用旧补丁。历史 Replay.command 属于另一套实验，禁止把缓存移入这里。

## 准备一次环境

在本机非同步目录解压。用可信 Python 3.11+ 环境，依赖见 requirements.txt。优先使用上级目录 .venv/bin/python，也可在终端设置 ADVOICE_PYTHON。安装依赖和取得获准使用的模型权重应在接触病例前完成。若已有离线 wheel 目录，可从包根目录执行以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links /path/to/wheels -r offline/requirements.txt
# 仅在需要本地 GGUF 时安装对应平台构建
.venv/bin/python -m pip install --no-index --find-links /path/to/wheels llama-cpp-python
```

启动器在 macOS 使用 sandbox-exec 禁网，Linux 使用 libseccomp.so.2。未能阻断 socket 则停止。Python 审计钩子额外拒绝子进程和 socket。不要直接运行内部 run.py。没有自动下载或托管推理。沙箱不控制其他软件的云同步、终端记录或系统备份。输出不得置于 Git 工作区。真实数据建议在授权离线设备运行。不要上传目录、模型、终端原始错误或截图中的标识信息。

## 两步操作

1. 双击 Train.command。选择队列、包含 data_audit 的目录、必要时选择 artifacts 根目录，确认 synthetic 合成测试或 local-research 本地研究。T + S 只训练监督基线。选择 Agent 后按事先确定的顺序逐个选择本地 GGUF 指令模型，模型必须兼容 llama-cpp-python 和聊天模板。比较模型趋势至少需要两个不同权重。无真实权重时不会用模拟 Agent 补位。可选声学堆叠只接受预先提取的 NPZ。训练阶段会生成测试预测，但不计算测试指标。完成时自动打开含 READY.json 的时间戳目录。
2. 核对 plan.json 的队列、来源、模型顺序和输入后，双击 FinalTest.command，选择上一步目录。此阶段不推理、不拟合，校验冻结记录后才评分。查看 SUMMARY.json、队列目录下的 results.json、metrics.csv 和 paired_effects.csv。重复评分会停止。检测到来源变化请检查原因，禁止覆盖旧锁。

输出默认在 ~/Library/Application Support/ADvoiceLocal/。本机已有环境、权限或沙箱不符合要求时，请先修复环境。没有在真实 Mac 和真实 GGUF 上做过本轮验收。

## 输入契约

- ROOT/data_audit/full_manifests/队列名/manifest.csv 需要 subject_id、case_id、audio_sha256、split、label。split 使用 train 或 test。Agent 模式还需 task_type 和 language。duration_sec、speaker_role_source 用于追踪。测试标签必须在冻结前已固定，缺失时不能依靠替换清单评分。
- ART/队列名/analysis_manifest.csv 含 subject_id、case_id、audio_sha256，必须与源记录逐项匹配。ART/队列名/subject_features.csv 每人一行，使用项目原有派生指标规范，详见 packets.py 的 BASE_COLUMNS 及 configs/metrics。存在 dataset_id 或 split 时必须一致。Agent 另需 recording_transcripts.csv，含 case_id、text，可选 subject_id。不得混入诊断目录、标签、随访结局或跨折拟合特征。
- 声学和文本 NPZ 各有字符串数组 subject_ids 与数值矩阵 embeddings，行数及受试者集合必须匹配，禁止 pickle。仅用独立预训练或可证明无泄漏的特征，保存提取版本。该程序不训练编码器，不做原始录音分离或自动转录。
- 本地 GGUF 只做推理。训练部分包括 T、S 及有回答时的校准和融合。若模型资源不足、上下文超限或加载失败时会停止。已完成冻结、仅推理中断的任务，可用原 train 命令和相同参数追加 --resume 恢复。权重内容、上下文和顺序不允许更改。不要将直接阅读分支的模型失败计为正确回答。

## 可复现命令

在包根目录执行。路径均为占位符，每次实验创建独立的新 OUT。选择一种训练命令，然后评分一次。

```bash
ROOT="/path/to/authorized/root"
OUT="$HOME/ADvoice-results/run-001"
PY=".venv/bin/python"
"$PY" -B offline/launch.py train "$ROOT" --dataset PROCESS_2 --tier local-research --output "$OUT" --gguf /path/to/first.gguf /path/to/second.gguf
"$PY" -B offline/launch.py test "$OUT"
```

去掉 --gguf 及其参数即为监督实验。可加 --artifacts /path/to/artifacts、--audio /path/to/mhubert.npz /path/to/whisper.npz、--text-embedding /path/to/text.npz。默认上下文 32768，变更 --context 需要新实验。合成测试使用 --tier synthetic 和测试包的 example_run。更多比较细节见 ../docs/ENGINEERING_LOG_zh.md。

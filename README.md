# MoE Expert Prediction

使用 `uv` 管理环境：安装适合机器的 GPU 驱动后，在项目根目录执行 `uv sync`；PyTorch 的具体 CUDA 版本可按集群环境通过 uv 的 PyTorch index 配置调整。所有命令在项目根目录执行。

```bash
uv run python train.py --config configs/smoke.yaml --output runs/smoke
uv run python train.py --config configs/experiments/P1_A.yaml --output runs/p1_a
uv run python train.py --config configs/experiments/P1_A.yaml --output runs/p1_a --resume runs/p1_a/last.pt
uv run python run_experiments.py configs/experiments/*.yaml --output runs/comparison
```

正式配置共 P0 和 P1–P4 的 A/B 九组。批量入口串行执行，输出各实验的 `config.yaml`、`splits.json`、`metrics.jsonl`、`last.pt`、`best.pt`、`results.json` 和 `console.log`，以及汇总 `summary.csv`；非空实验目录会跳过以防覆盖，失败不会中断后续实验。配置 `base` 相对当前 YAML 路径，嵌套字段递归覆盖。恢复要求配置与原 checkpoint 一致，并使用原输出目录；保存优化器、调度器和随机状态。按验证 Decode Recall@8 选择 best，最终对 best 分别评价验证集和测试集。测试集不应用于选择实验。

数据采集端定义：每个请求单独一个目录；token、position、phase 为一维 NPY，phase 0 为 prefill、1 为 decode。`expert_ids.bin` 为 `[T,40,8]` int32，`expert_scores.bin` 为 `[T,40,256]` float32 原始 router logits，`hidden_states.bin` 为 `[T,8,2048]` BF16 位模式，slot 顺序是 `[3,4,11,12,19,20,27,28]`。每个请求的首 token 无前驱，P0 历史 logits 填零；decode 首 token 的前驱是同请求最后一个 prefill token。数据文件按需 mmap，分层随机按请求划分，五个桶各为 400/50/50。可在 config 设置 `train_phase` 为 `prefill`、`decode`、`both`；验证和测试始终包含两阶段并单独报告 Decode。`sequence_length` 大于 1 时，batch 为 `[B,T,...]`，请求边界处截断并用 `mask` 标记补齐；长度为 1 时仍保留 T 维。序列长度与 batch size 的乘积决定每批的最大 token 数。用于冒烟测试的 `max_tokens_per_request` 分别截取每个阶段的开头，不用于正式训练。

模型的 `forward(batch)` 返回 `[B,T,8,256]` logits。增加模型时在 `moe_prediction/models/` 新建模块，提供 `build(config, module, model_path)`；batch 含 `mask`、`phase`、`target_ids`，P0 另有 `token_ids`、`previous_logits`，其他模块有 `hidden`。baseline 的 `layers: 0` 是 Linear，大于 0 是 MLP。损失将每层 Top-8 ID scatter 为多标签；每层 Recall@8 为预测 Top-8 与真实 Top-8 交集除以 8，整体为各层均值。P0 仅读取模型 safetensors 索引所指的词嵌入权重并冻结，不加载其他权重。

注意训练集 token 数量巨大，完整遍历十分耗时；训练采样按块随机化以避免分配全部 token 的随机索引。`num_workers` 和 `batch_size` 应根据存储带宽及 GPU 内存调整。输出路径由 YAML 的 `output_dir` 指定，也可通过 `--output` 覆盖；其余超参数在 YAML 中设置。

## E1–E6 的 18 个任务

`configs/e18/` 提供 E1、E2 和 E3–E6 各自四个独立预测器的配置；公共训练设置在 `common.yaml`。运行 `scripts/run_e18.sh runs/e18` 可串行运行 18 项。集群作业 `sbatch scripts/e18_job.sbatch` 先用真实训练和验证数据对全部任务逐项进行 GPU 前向、反向及 Decode 评估，包含 GRU 因果性和样本状态隔离检查；全部预检通过才开始正式任务。每项独立保存配置、日志、checkpoint 与评估，`summary.csv` 记录整体、Decode 和每目标层 Recall@8，以及失败原因。

所有任务使用相同的请求划分、种子、优化器、损失、batch size 和 16 token 序列长度。模型保留训练框架的 `[B,T,8,256]` 输出，单 token 的预测为 `[B,8,256]`。GRU 为单向网络，每个请求内的长度至多为 16 的序列块从零状态开始，块内只依赖当前及之前的 token；状态不会跨块或跨请求传递。块长度之外的更长历史当前不会被 GRU 保留。

项目 PyTorch 固定为 CUDA 12.9 版本，匹配当前 GPU 节点驱动；修改目标集群时需要相应修改 `pyproject.toml` 中的 PyTorch index，重新执行 `uv lock && uv sync`。

## 四卡并行和数据读取优化

`scripts/e18_parallel.sbatch` 作为 Slurm 数组任务提交时，每个数组元素独立运行一个实验。建议并发上限为 4，每项申请 1 张 A100、8 个 CPU 和 256 GiB 内存。每个实验先运行 GPU 预检；失败只影响对应任务。`scripts/e18_summary.sbatch` 可设置为数组任务的 `afterany` 依赖，在所有元素结束后汇总成功与失败。训练输出位于 `/home/tuxiangqi/moe_prediction_runs/e18_optimized_<数组作业ID>/tasks/<实验名>/`。

训练采样在块之间随机，块内按 token 顺序批量读取，以减少共享存储上的随机访问；所有实验使用同一采样方式及相同的划分和超参数。4 个 loader worker 分别预取 8 个 batch；操作系统可利用内存缓存共享存储页面，不预先将整套 TB 级数据装入内存。每 60 秒输出进度和吞吐，每 30 分钟写入可恢复的 `last.pt`。如中断，可用相同配置和输出目录，通过 `--resume <输出目录>/last.pt` 从保存的 batch 继续。验证和测试仍使用完整划分。

## batch 128 实验

`configs/e18_batch128/` 是独立配置组，每批 128 个序列、每序列 16 个 token，保留统一的请求划分和其余训练设置。相比原来的 batch 8，相同 epoch 的优化步数约为原来的 1/16；不能把两种 batch 下的训练过程或模型结果混为同一套对比。可用 `scripts/e18_batch128.sbatch` 提交，结果和检查点保存在 `/home/tuxiangqi/moe_prediction_runs/e18_batch128_<数组作业ID>/`。

## 紧凑输入缓存与瓶颈诊断

训练日志新增 `loader_wait_seconds` 和 `loader_wait_fraction`，表示本 epoch 主进程等待 DataLoader 返回 batch 的累计时间及其占墙钟时间的比例。CUDA 异步执行下，这不是 GPU 空闲率；但持续很高时应优先排查输入链路。修改代码不会影响已经启动的 Python 进程，下一次启动才生效。

P0 原始 logits 为每 token 40KB，只取最后一层 1KB，读取跨步为 40KB；P1–P4 每 token 的 hidden 原始为 32KB，只取其中一份 4KB。共享文件系统和页面缓存仍可能承受额外读取及页面访问。申请更多 Slurm 内存不会自动预加载或改变这种布局。

可提前生成数值完全相同的连续输入。优先放节点本地 SSD；若无本地盘，也可放共享存储以缩小后续训练的读取范围。使用独立目录，对应一套不可变原始数据；原始数据变更后应换新目录。先用 `--limit 5` 试运行，再移除该参数生成全量缓存。准备期间会读取原始文件，避免与全部训练并行争抢存储带宽。以下命令中的路径需换成实际缓存路径：

```bash
PYTHONPATH=. .venv/bin/python scripts/prepare_cache.py \
  --root /cognitive_comp/tuxiangqi/datas/moe_prediction \
  --output /path/to/cache --fields scores_l39 hidden_s0 hidden_s2 hidden_s4 hidden_s6
```

scheme A 的 P1/P2/P3/P4 分别使用 `hidden_s0/s2/s4/s6`，scheme B 使用 `hidden_s1/s3/s5/s7`。在新实验 YAML 的 `data` 中设置 `cache_root: /path/to/cache`。缺失的缓存按请求回退原始数据，支持分批准备；已存在但形状或类型错误的缓存直接报错。缓存文件以临时文件写完后原子发布，不改写原始数据。每 token 缓存成本为 P0 1024 字节、每个 hidden slot 4096 字节；应先核算磁盘容量。

worker 是 DataLoader 子进程，与 OMP 计算线程不同。当前每任务 8 CPU、4 worker，`prefetch_factor: 8` 已预取 32 个 batch；不要仅因为申请了 256GB 内存就继续增大预取。建议在相同数据和 batch 上逐项比较 worker=2/4/6/8 的稳定吞吐，再决定是否增加 CPU 申请。共享存储带宽饱和后，更多 worker 可能使读取更慢。batch 增大会改变优化步数和训练轨迹，应作为独立实验。

## 同卡多架构训练（独立工作树版本）

新的 `train_group.py` 将同一模块、同一输入的一组网络放在一张 GPU 上。在训练、验证、测试三个阶段，每批输入只读取并搬到 GPU 一次，随后依次运行各网络。网络参数、梯度、优化器、学习率调度器和最佳验证分数各自独立。它们同时常驻显存，不要求 CUDA kernel 同时执行。模型越多计算越多，实际加速需要在 A100 上测量。

原有模型接口已经支持动态加载内置 `model.type`。现在也支持 YAML 指定自定义 Python 文件：

```yaml
model:
  file: ../../custom_models/model.py  # 相对于声明此字段的 YAML，而非当前工作目录
  width: 512
  layers: 3
  dropout: 0.1
```

该 Python 文件实现 `build(config, module, model_path)`，返回 `torch.nn.Module`。框架把完整 `model` 配置传入 build，模型自行解释层数、隐藏宽度等字段，不需要修改训练器或注册表。自定义文件会作为 Python 代码执行，应使用自己的可信文件。可直接复用 `moe_prediction.models` 内的组件。

接口约定：`forward(batch)` 返回 `[B,T,8,256]` logits，不修改共享 batch，也不缓存跨 batch 的隐藏状态。P0 输入为 `token_ids: [B,T]` 和 `previous_logits: [B,T,256]`；P1–P4 输入为 `hidden: [B,T,2048]`。标签为 `target_ids: [B,T,8,8]`，另有 `[B,T]` 的 phase 和 mask。序列边界和 mask 语义保持原样。A/B 分别选择已有定义的不同 hidden slot。

`configs/groups/` 提供九个分组：P0、P1_A/B、P2_A/B、P3_A/B、P4_A/B；将现有 18 个 batch128 实验配为每组两个架构。后续可在一组中增加任意数量的独立模型 YAML，例如：

```yaml
models:
  mlp192: ../e18_batch128/E3_P1.yaml
  resmlp256: ../e18_batch128/E5_P1.yaml
  my_architecture: ../my_models/p1_a.yaml
```

同组要求 seed、device、完整 data/prediction 配置、batch_size、epochs、bf16 一致，不一致时启动前报错；模型架构、宽度、层数、loss、学习率、weight decay、梯度裁剪、调度器可不同。成员名称须为合法 Python 标识符。组内使用可重现的公共随机流；带 dropout 的模型，改变组成员或顺序会改变随机数消耗，不能声称与单独训练逐位一致。相同组配置的断点恢复会保存和恢复随机状态。

从新工作树根目录运行：

```bash
uv sync --locked
uv run --locked python train_group.py --config configs/groups/P1_A.yaml --dry-run
uv run --locked python train_group.py --config configs/groups/P1_A.yaml --output runs/my_group/P1_A
uv run --locked python train_group.py --config configs/groups/P1_A.yaml --output runs/my_group/P1_A --resume
mkdir -p runs/slurm
sbatch scripts/grouped.sbatch
```

Slurm 默认九组、最多四组并发，每组一张 GPU、8 CPU、256GB 内存，OMP 线程数 1，DataLoader worker 数沿用组成员的 YAML。它使用提交目录作为项目根，因此必须在新工作树根目录提交。新任务不会接管、取消或恢复旧入口的任务；旧单模型 checkpoint 与组 checkpoint 格式不同。

所有新分组训练输出限制在本工作树内，拒绝指向项目之外的路径（包含跳转到外部的软链接）。默认 `runs/grouped/<组名>/`；Slurm 为 `runs/grouped_<数组ID>/<组名>/`。每组包含：

- `group.yaml`：本组完整配置；`last.pt`：所有模型、优化器、随机状态、epoch 和下一 batch 的统一恢复点。
- `<模型名>/config.yaml`、`splits.json`、`metrics.jsonl`、`best.pt`、`results.json`：每个模型的配置、划分、每轮指标、最佳模型及最终验证/测试结果。
- `summary.json`：本组各模型最终结果；进度和错误写入标准输出，Slurm 日志在项目的 `runs/slurm/`。

默认每 30 分钟以及每轮结束写入组 checkpoint；组成员必须整体恢复。`best.pt` 用于评估和推理，恢复训练使用组根目录的 `last.pt`。已有非空结果目录需要显式 `--resume`，避免覆盖。OOM 或某个模型失败会令该组失败，重新启动时回到最近的统一恢复点。

## Router 架构与 Loss 实验

新增架构继续使用现有 Dataset、Trainer、分组训练和 `[B,T,8,256]` 输出约定。原有 MLP-192、ResMLP-256 配置与历史结果保留。

| `model.type` | 实现 | 配置 |
| --- | --- | --- |
| `frozen_router` | 八个目标层的原始 gate 权重直接映射当前输入，只评估 | 无可训练参数 |
| `router_residual` | Frozen logits 加可训练 MLP 修正，输出层零初始化 | `residual_width: 32/64/128` |
| `layer_heads` | 共享特征提取器后接八个独立 MLP head | `width`, `layers`, `head_width`, `head_residual` |
| `router_adapter` | 输入 hidden 加 bottleneck Adapter 修正，再经冻结 gate | `adapter_rank: 64` |

只读取目标八层的 `mlp.gate.weight`，不加载完整语言模型。目标层仍为 P0 的 0–7、P1 的 8–15，依此至 P4 的 32–39。这里直接应用原始线性 gate，不额外引入原语言模型的层归一化或中间计算；Frozen Baseline 衡量的是当前输入对后续 gate 的跨层迁移能力。

P0 的 Frozen 主分支只对当前 token 的 2048 维冻结 embedding 应用 gate，等价于为历史输入的列补零。P0 的 Residual、Adapter 和 Layer Heads 分支使用完整的 `[embedding, previous_layer39_logits]` 2304 维输入。Residual 修正八层 logits，Adapter 修正共享的 2048 维特征。所有新增 P0 网络都是逐 token 网络，不引入新的序列状态。P1–P4 的 scheme A/B 继续分别读取 `[3,11,19,27]` / `[4,12,20,28]`。

| `loss.type` | 定义 | 主要配置 |
| --- | --- | --- |
| `bce` | 原有多标签 BCE | `positive_weight`, `negative_weight` |
| `weighted_bce` | 正负项分别加权，示例为 31:1 | `positive_weight: 31`, `negative_weight: 1` |
| `bce_ranking` | BCE + hard-negative pairwise softplus 排序 | `bce_weight`, `ranking_weight`, `ranking_negatives`, `ranking_margin` |
| `bce_kl` | BCE + `KL(teacher || student)` | `bce_weight`, `kl_weight`, `temperature` |
| `ranking_kl` | Ranking + KL，不含 BCE | `ranking_weight`, `kl_weight`, `temperature` |

Ranking 默认取分数最高的 16 个非真实专家，与真实八个专家两两比较，计算 `softplus(margin + negative_score - positive_score)` 的均值。KL 使用同一 token、同一目标层完整 256 维教师 logits，temperature softmax 并乘 `temperature²`。各项按层/专家或正负配对平均，最后按有效 token 平均，padding 不参与 Loss。`weight` 可整体缩放损失。

只有包含 KL 的组才开启 `teacher_logits` 读取；普通 BCE 实验不额外读取教师数据。教师取当前 token 的目标八层原始分数，不使用上一 token logits，也不使用 Top-8 标签替代。KL 会增加完整分数文件的 I/O，现有单层 P0 紧凑输入缓存不能替代教师数据。这些是可配置的基线实现，不声称逐项复现 PROBE、LES 或 SeqMoE 的论文配方。

`configs/router_study/groups/` 提供 18 组：九种模块/输入分别具有 `*_architectures.yaml` 和 `*_losses.yaml`。架构组固定 BCE，比较 Frozen、Residual 32/64/128、普通/Residual Heads、Adapter64 和原有可用 MLP/ResMLP；Loss 组固定 MLP-192 比较五种监督。P0 不额外添加 ResMLP-256 或新序列模型。没有做架构与 Loss 的全组合搜索，其他搭配可直接修改独立 YAML。

从本工作树根目录运行：

```bash
uv run --locked python train_group.py --config configs/router_study/groups/P1_A_architectures.yaml --dry-run
PYTHONPATH=. uv run --locked python scripts/preflight_router_study.py \
  --config configs/router_study/groups/P1_A_losses.yaml --device cuda \
  --output runs/router_preflight/P1_A_losses_cuda.json
uv run --locked python train_group.py \
  --config configs/router_study/groups/P1_A_architectures.yaml \
  --output runs/router_study/P1_A_architectures
# 按组顺序执行，直接复用现有分组 Trainer：
uv run --locked python run_model_suite.py \
  configs/router_study/groups/P1_A_architectures.yaml \
  configs/router_study/groups/P1_A_losses.yaml --output runs/router_study
```

批量入口失败后继续其他组，在 `suite_status.json` 记录状态；`--resume` 恢复最近的组 checkpoint，完整完成的组跳过。所有新分组结果保存在本项目内部。需要提交全部分组时：

```bash
mkdir -p runs/slurm
sbatch scripts/router_study.sbatch
```

Slurm 为 18 个数组任务，最多四组并发，每组一张 GPU；结果在本项目 `runs/router_study_<数组ID>/`。可用 `SUITE_OUTPUT=runs/<已有目录>` 指定本项目内的恢复目录。同组所有模型常驻显存，应先在目标卡检查显存和吞吐，再决定是否拆分组。

所有评估输出 All/Decode 的整体与逐层 Recall@8、@12、@16；分母始终为真实八个专家，而非预测数量 K。仍按验证 Decode Recall@8 选择每个模型的 best，测试集不参与选择。批量入口写出 `comparison.csv`，包含架构、输入、Loss 完整配置及全部指标。只汇总结果并只读纳入历史 baseline：

```bash
uv run --locked python run_model_suite.py --summarize-only \
  --output runs/router_study --include-results /path/to/historical/baselines
```

历史结果缺少 Recall@12/16 时对应列留空，不推算、不覆盖；补齐需用旧 best checkpoint 重新评估。

## 默认轮数与早停

新工作树默认最多训练 50 个 epoch（冒烟测试仍显式限定为 1 个），每轮完整验证后监控验证集 **Decode Recall@8**，分数越高越好。默认配置：

```yaml
training:
  epochs: 50
  early_stopping:
    enabled: true
    patience: 5
    min_delta: 0.0001
```

当验证分数超过早停参考分数加 `min_delta` 时，更新参考分数并清零计数；否则累计一次，连续 5 轮后停止。`min_delta` 为绝对 Recall 增量（0.0001 即 0.01 个百分点）。`best.pt` 按实际最高验证分数保存，即使改善小于 `min_delta` 也会保存；早停参考分数和实际 best 分开维护。并列分数不覆盖 best。

单模型和同卡分组训练均支持早停。组内每个模型独立计数和停止；已停止模型不再训练或重复逐轮验证，其余模型继续，全部可训练模型停止后结束该组。Frozen Router 始终只评估。最后从各自 best 恢复参数再评估验证集和测试集。

`last.pt` 保存早停参考分数、未改善轮数和停止状态，断点恢复不会重新计数或重新训练已停止模型。每轮指标也记录早停状态，日志输出 `early_stop` 事件。设置 `enabled: false` 可关闭早停。默认 cosine 调度仍以 `epochs` 上限为周期。

这些配置变更只影响新工作树中新启动的训练，不影响原项目正在运行的任务。恢复仍要求使用 checkpoint 对应的完整配置；不要拿修改后的 50 轮配置直接恢复旧 3 轮任务，应使用旧任务保存的配置或启动新实验目录。

## 当前五组 B 输入任务

`configs/b_only/groups/` 只包含 P0、P1_B、P2_B、P3_B、P4_B。P0 保留原输入，后四组只采用 `[4,12,20,28]` 的 hidden。每组共用一个 DataLoader，batch128 × sequence16；8 个加载进程，每进程预取 4 批。`scripts/b_only.sbatch` 提交一个五元素数组，最多五卡并发，每项申请 1 GPU、12 CPU、256GB 内存。

P0 有 10 个可训练模型和一个 Frozen 参考，其余每组有 11 个可训练模型和一个 Frozen 参考。包含 MLP192/512、可用的 ResMLP256、普通/Residual Heads、Router Residual32/64/128、Adapter64。训练统一 BCE+Ranking（默认权重0.1），Router Residual64 另比较0.03与0.3。沿用50轮上限及独立早停。

真实 A100-SXM4-80GB 的整组驻留、三步训练及评估预检已通过：P0 峰值预留约10.85 GiB，其余每组约0.45 GiB。报告在 `runs/b_only_preflight/a100.json`。这是固定 batch/序列长度的小批次显存检查，不是完整训练效果或吞吐评测。

本次作业数组为113503，旧训练113497及汇总113501已取消，旧结果保留。输出在 `runs/b_only_113503/<组名>/`，配置快照与资源记录在其根目录的 `submission.json`，Slurm 日志在 `runs/slurm/b-only-113503_<数组索引>.out/.err`。一个数组有一个总作业ID，但 squeue 可能将正在运行的元素分行显示。全部结束后可运行 `uv run --locked --no-sync python run_model_suite.py --summarize-only --output runs/b_only_113503` 生成总对比表。

任务113503因48小时申请无法回填，已撤回；修正版数组为113504，结果目录为 `runs/b_only_113504/`。每次分配12小时，到期前120秒自动重新排队，使用同一目录最近的原子 checkpoint 继续，保留日志。

按单一 squeue 作业要求，数组113504已撤回，改为单作业113509：`scripts/b_only_single.sbatch` 一次申请5卡/60CPU/1280GB，`scripts/run_b_only_single.py` 为五个训练进程分别设置唯一 CUDA_VISIBLE_DEVICES。每组仍独立共享8个DataLoader worker，输出在 `runs/b_only_single_113509/<组名>/`，各组日志在该目录的 `logs/`，总Slurm日志为 `runs/slurm/b-five-113509.out/.err`。到时整个作业重排队，完成的组跳过，未完成的组从最近checkpoint恢复。切换时无checkpoint，旧启动阶段进度从头运行，旧目录保留。

当前正式作业为113510（单作业五卡）：按用户要求将五组batch从128改为512，未进行额外测试或benchmark，学习率、序列长度16、8个worker均不变。输出继续使用 `runs/b_only_single_113509/`，旧checkpoint备份为各组 `last.batch128.pt`。显式 `--allow-batch-size-change` 只允许恢复时改变batch，其他配置仍严格核对；checkpoint记录 `next_sample`，旧checkpoint按原batch换算，保证不因batch变化跳过数据。Slurm总日志为 `runs/slurm/b-five-113510.out/.err`。

P1–P4数据加载卡顿诊断：worker内核CPU很高、磁盘读取无增长、节点compact_isolated计数剧增，怀疑NumPy大数组申请THP导致同步内存整理。五组启动器现为训练子进程设置 `NUMPY_MADVISE_HUGEPAGE=0`，其DataLoader worker继承该设置；不改节点全局THP策略，不改变数据数值、batch512或优化器。启动日志 `data_runtime` 记录实际NumPy大页开关，需结合修复后正式训练日志确认效果。

当前保守恢复方案：P0维持batch512、8worker、预取4；P1_B–P4_B改回batch128、4worker、预取2。全部训练子进程关闭NumPy大页申请。显式恢复允许batch/worker/prefetch三项改变，样本游标和模型、优化器、早停状态保留，其他配置仍严格匹配。作业ID仍为113510，结果目录不变。此举优先恢复正常训练，不做额外超参数搜索。

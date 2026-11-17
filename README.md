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

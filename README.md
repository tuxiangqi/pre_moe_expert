# MoE Expert Prediction

在项目根目录运行 `uv sync`。

| 文件 | 内容 |
|---|---|
| [data.yaml](configs/data.yaml) | 数据目录 `root`、请求划分、序列长度和读取参数 |
| [training.yaml](configs/training.yaml) | 公共训练参数和学习率调度设置 |
| [losses.yaml](configs/losses.yaml) | 各个损失配方的类型、权重和参数 |
| [train.yaml](configs/train.yaml) | 8 层预测入口，列出每个 P 的模型实验，并引用数据、训练和损失配置。预训练权重目录由 `model_path` 设置 |
| [train_stride4.yaml](configs/train_stride4.yaml) | 全 40 层数据上的 4 层跨层预测配置（按序 `P0`–`P9`，对应目标层 `0–3` 至 `36–39`） |
| [train_stride2.yaml](configs/train_stride2.yaml) | 全 40 层数据上的 2 层跨层预测配置（按序 `P0`–`P19`，对应目标层 `0–1` 至 `38–39`） |

| 配置 | 模型输入（零起始层号） | 八个目标层 |
|---|---|---|
| `P0_1` | 上一 token 的第 39 层 hidden state，拼接当前 token 的 embedding | 0–7 |
| `P0_2` | 上一 token 的第 36 层 hidden state | 0–7 |
| `P1` | 当前 token 的第 4 层 hidden state | 8–15 |
| `P2` | 当前 token 的第 12 层 hidden state | 16–23 |
| `P3` | 当前 token 的第 20 层 hidden state | 24–31 |
| `P4` | 当前 token 的第 28 层 hidden state | 32–39 |

每个请求位于数据目录的 `<分桶>/<请求>/` 下。读取器根据该请求的 `layers.json` 查找 hidden state 在 `hidden_states.bin` 中的位置。新采集的数据应包含第 4、12、20、28、36、39 层。请求首 token 的历史 hidden state 填零，decode 首 token 仍取同一请求最后一个 prefill token 的 hidden state。数据按请求分桶划分训练、验证和测试集。

## 提交到计算节点

从项目根目录执行。每次提交一个 P 模块，默认在 `pos` 分区申请一张 HGX GPU。一个训练进程在这张卡上运行该模块的全部模型，共用每个数据划分的 DataLoader。正式训练默认时限为 72 小时，可在 `sbatch` 提交时用 `--time` 覆盖。

```bash
uv sync --locked
mkdir -p runs/slurm
sbatch scripts/train_prediction.sbatch P1
```

默认使用 `configs/train.yaml`，训练结果默认带上机器 IP 与 Git 短哈希后缀（脏工作区追加 `-dirty`），写入 `runs/P1_<作业号>_<IP>_<gitsha>/`，并在运行目录生成 `run_meta.json` 记录完整提交号、节点和启动时间。日志位于训练输出目录下的 `slurm/<作业号>/slurm.out` 和 `slurm.err`。`runs/slurm/` 用于接收 Slurm 启动阶段的临时日志，作业开始后会将它们移入对应目录。

用 `--config` 提交自定义模型组。续训时传入原 YAML 和原输出目录，并加上 `--resume`。每次提交按作业号分别保存日志。

```bash
sbatch scripts/train_prediction.sbatch P1 --config p1_example.yaml --output runs/p1_example
sbatch scripts/train_prediction.sbatch P1 --config p1_example.yaml --output runs/p1_example --resume
```

也可以在一个 Slurm 作业内跑多个 P 模块（可通过 `CONFIG` 指定 `train_stride4.yaml` / `train_stride2.yaml`），每个模块各占一张 GPU：

```bash
sbatch --export=ALL,CONFIG=configs/train_stride4.yaml scripts/train_predictions.sbatch P0 P1 P2 P3
sbatch --gres=gpu:hgx:2 --cpus-per-task=16 --mem=512G --export=ALL,CONFIG=configs/train_stride4.yaml scripts/train_predictions.sbatch P8 P9
```

各组结果位于 `runs/moe_train_<作业号>_<IP>_<gitsha>/<P 模块>/`。作业日志和各组标准输出、错误日志都在该目录下的 `slurm/<作业号>/`。

## 单机多卡与双机同步

在无 Slurm 的多卡节点（如 `192.168.81.13`）上，用 `scripts/train_predictions_local.sh` 按指定 GPU 并发启动多组预测（加 `--bg` 后台运行），结果写入 `runs/moe_train_<时间>_<IP>_<gitsha>/`：

```bash
bash scripts/train_predictions_local.sh --bg --gpus 0,1,2,3 --config configs/train_stride4.yaml P0 P1 P2 P3
```

在 `192.168.77.1` 与 `192.168.81.13` 任意一端运行 `scripts/sync_runs.sh`，通过增量 `rsync`（无 `--delete`）全量双向合并两边 `runs/` 结果：

```bash
bash scripts/sync_runs.sh --dry-run   # 预览待传输文件
bash scripts/sync_runs.sh             # 默认全量双向同步（pull + push）
bash scripts/sync_runs.sh --no-pt     # 仅同步指标、配置与日志，跳过 .pt 权重
```

评测已训练模型在不同预取预算（如 `Top-8 / Top-10 / Top-12 / Top-16` 覆盖真实 `Top-8`）下的个数覆盖率与路由权重加权覆盖率：

```bash
uv run python scripts/eval_topk_coverage.py runs/moe_train_115907_* --ks 8,10,12,16
sbatch scripts/eval_topk_coverage.sbatch runs/moe_train_115907_* runs/moe_train_115908_* runs/moe_train_115909_*
```

## 训练入口

```bash
uv run python train.py --prediction P0_1
uv run python train.py --prediction P1
uv run python train.py --prediction P1 --output runs/P1_experiment
uv run python train.py --prediction P1 --output runs/P1_experiment --resume
```

两个 P0 默认共训 MLP512 和 ResMLP256，P1–P4 各自默认共训八个实验，每次用 `--prediction` 启动一组。组内每个数据划分共用一个 DataLoader，每批数据传到 GPU 一次，组内模型依次完成更新。每个实验通过自己的 `loss` 引用一份损失配方，也可以在自己的 `training` 中覆盖学习率、调度器和早停。每个实验有独立的优化器、调度器、best 和早停状态。

### 同卡多模型并发与编译加速（`multi_stream` & `compile`）

同组多模型共训时，可在 `training` 配置中开启以下两项 GPU 加速选项（默认均关闭，向后兼容）：

```yaml
training:
  multi_stream: true    # CUDA 上为组内每个活跃模型分配独立 CUDA Stream 并发提交核函数，充分利用空闲 SM
  compile: true         # 在 CUDA 上对每个模型启用 torch.compile 融合小算子（也可直接填模式字符串，如 "default"）
  compile_mode: default # 可选；与 multi_stream 同开时会自动避免 CUDA Graphs 冲突并回退到 default
```

- **Checkpoint 无缝兼容**：保存/恢复 `best.pt` 与 `last.pt` 时自动解包 `torch.compile` 的 `_orig_mod`，编译与非编译权重可自由互换续训。
- **4 路 Hyper-Connections 与 `layer_first` 布局**：数据集读取器自动识别 `layers.json` 中的 `hc_count`（如 Qwen4 的 4 路残差流 `[L, T, 4, 2048]`）、`hidden_layout: "layer_first"` 与 `expert_scores_dtype: "bfloat16"`，并支持通过 `aux_curr_hidden_layer` 融合当前 token 的连续多隐藏层。Qwen4 4 路 HC 正式与对比配置见 [configs/train_qwen4_hc4_phaseA_full.yaml](configs/train_qwen4_hc4_phaseA_full.yaml) 和 [configs/train_qwen4_hc4_phaseA_v2_4090.yaml](configs/train_qwen4_hc4_phaseA_v2_4090.yaml)。

P1–P4 的 ResMLP256、四种两阶段反馈和阶梯版 Router Residual128 使用 BCE + 0.1 × Ranking + 0.1 × Top-8 等权 CE，学习率在第 6、12、18 轮结束后各减半。另一版 Router Residual128 和两个 P0 使用 cosine 与 BCE + 0.1 × Ranking。Router Residual64 使用同一 cosine 配方，Ranking 权重为 0.3。验证集 Decode Recall@8 决定 best 和逐模型早停，默认 patience 5、min_delta 0.0001。

## 组合损失

在 `configs/losses.yaml` 用 `terms` 列出需要的损失项。每项的 `weight` 乘在该项损失上，省略时为 1。模型在 `configs/train.yaml` 中通过 `loss` 选择配方。示例在原 BCE + Ranking 上再加一项 Boundary Ranking。

```yaml
bce_ranking_with_boundary:
  terms:
    bce: {weight: 1.0}
    ranking: {weight: 0.1, negatives: 16, margin: 1.0}
    boundary_ranking: {weight: 0.2, margin: 0.1}
```

`hard_weighted_bce` 对预测 Top-8 的错选和漏选专家使用 3 倍 BCE 权重，其余专家权重为 1。`boundary_ranking` 使用真实正例里 logits 最低的 4 个专家和真实负例里 logits 最高的 4 个专家，默认 `margin: 0.1`。两项均可单独使用，也可和 `bce`、`ranking`、`ce`、`kl` 组合。现有配方继续使用原有配置。

## 日志和续训

- `metrics.jsonl` 每模型每轮一行，包含训练 loss、当轮学习率、batch size、验证和测试 loss，以及两套数据上全阶段和 Decode 的平均、逐层 Recall@8。逐层结果按上表的目标层顺序排列。
- `config.yaml` 保存该模型实际使用的超参数。`results.json` 保存 best checkpoint 在验证集和测试集上的结果。输出多个模型时，这些文件位于各自的模型子目录，组根目录另有 `summary.json`。
- `last.pt` 位于训练输出根目录，保存共用的采样进度和各模型的恢复状态。中断后使用原配置、模型选择和输出目录执行 `--resume`。

## 扩展

输入插件在 `moe_prediction/predictions/`，每个脚本导出一个 `prediction`，用于指定 hidden 层、token 偏移、是否拼接 embedding 和起始目标层。在 `configs/train.yaml` 的 `predictions` 中增加同名条目，即可用 `--prediction` 选用插件。

模型实现在 `moe_prediction/models/`，通过 `build(prediction, model_path)` 构建。层数、隐藏层宽度等结构参数写在 Python 模块里。模型从 batch 的 `hidden` 字段取已组装的输入，输出 `[B,T,8,256]`。在对应 P 的 `models` 中添加实验名、模型 `path` 和损失配方 `loss`。同一个模型路径可以对应多个实验名，分别选择损失或学习率调度。`base` 和 `includes` 中的文件路径相对于写出该引用的 YAML。

E1–E6、A/B、旧冒烟配置和紧凑缓存说明见 [历史实验](experiments/legacy/README.md)。

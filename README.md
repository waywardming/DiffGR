# DiffGR · 58 组生成式推荐实验

**代跑请用 `experiments/run.py`。** 从仓库根目录执行下面的命令。四个数据集的整数序列和两套 ZCR SID 已随仓库提供，无需下载预训练模型、重新量化或修改路径。每个任务独立使用一张 GPU。

## 1　安装与自检

以下示例使用 Linux、Python 3.11 和支持 CUDA 12.6 的 NVIDIA 驱动。已有匹配驱动的 PyTorch 2.7.1 环境可以跳过安装 torch 的那一行。

```bash
git clone https://github.com/waywardming/DiffGR.git
cd DiffGR
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r experiments/requirements.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0))"

python experiments/run.py plan
python experiments/check_protocol.py
python experiments/run.py smoke
```

`plan` 应列出 58 项并校验输入。`smoke` 对每项使用 8 条训练、2 条验证、2 条测试样本，跑两次更新、验证、保存和重载最佳权重，最后进行测试。看到 58 条 `[smoke]` 且进程正常退出即通过。小样本的指标可能全为零，结果单独保存在 `runs/smoke/`。

## 2　分配任务

| 任务 ID | 数据集 | 模型和顺序 | SID |
| --- | --- | --- | --- |
| 0–17 | MicroLens-50K | 每 3 个依次为 LLaDARec、Encoder-only AR、TIGER T5 2+2。每组 λ 从 0 递增到 5 | Multihead VAE + ZCR |
| 18–25 | Beauty、Sports、Toys、MicroLens-50K | 每 2 个依次为同骨干 MaskGR 关闭、开启历史监督 | Multihead VAE + ZCR |
| 26–33、34–41、42–49、50–57 | 按上述四个数据集顺序 | 每个数据集固定 8 种方法，见下表 | OPQ + ZCR |

| 模型 | Beauty | Sports | Toys | MicroLens-50K |
| --- | ---: | ---: | ---: | ---: |
| Guided | 26 | 34 | 42 | 50 |
| 同骨干 AR | 27 | 35 | 43 | 51 |
| DDM-Random-1 | 28 | 36 | 44 | 52 |
| Repeated-4 | 29 | 37 | 45 | 53 |
| DDM-Random-4 | 30 | 38 | 46 | 54 |
| Random Nested | 31 | 39 | 47 | 55 |
| MDGR 随机位置 · 滑窗 | 32 | 40 | 48 | 56 |
| MDGR 原版选位 · 滑窗 | 33 | 41 | 49 | 57 |

### 单机运行

按分工选择一条命令。省略 `--tasks` 会在一张卡上依次跑完 58 项。

```bash
# 示例一，先跑 Beauty 上的两版 MDGR
python -u experiments/run.py train --tasks 32-33

# 示例二，单卡顺序跑全部
python -u experiments/run.py train

# 示例三，两张卡分工，在两个终端分别启动
CUDA_VISIBLE_DEVICES=0 python -u experiments/run.py train --tasks 0-25
CUDA_VISIBLE_DEVICES=1 python -u experiments/run.py train --tasks 26-57
```

### Slurm 运行

先在共享文件系统的仓库根目录激活上面的环境。分区、显存、时间和并发数按集群额度调整。模板每个子任务申请 1 张 GPU、4 核、32 GB 主存、2 天，`%2` 表示最多同时运行两个子任务。建议先提交一组估算耗时。

```bash
export PYTHON_BIN="$(command -v python)"
sbatch --partition=GPUNorm --array=32-33%2 experiments/slurm.sh

# 整批提交时使用这一条，避免与上面两个任务同时重复提交
sbatch --partition=GPUNorm --array=0-57%2 experiments/slurm.sh
```

- **看进度**　查看 `slurm-作业号_任务ID.out` 或任务目录中的 `epoch_*.json`。每轮完成后写入 `last.pth`。任务到时、中断后用原命令重跑，从最近完整轮继续。已完成的正式任务自动跳过。
- **显存不足**　默认训练微批 64、验证批 16、测试批 2。可在命令末尾加 `--micro-batch 32 --val-batch 8 --eval-batch 1`。训练微批需整除有效 batch，程序自动做梯度累积。改配置重跑请用新的 `--output runs_small`，汇总时也传相同路径。
- **存储**　所有节点应使用同一个输出目录。同一任务有文件锁。请保留最佳权重，至少等汇总验收后再清理。

## 3　汇总并回传

```bash
python experiments/run.py summary
git rev-parse HEAD > runs/full/seed2026/commit.txt
tar -czf diffgr-results.tar.gz -C runs/full/seed2026 --exclude='*.pth' --exclude='*.lock' --exclude='*.tmp' .
```

确认 `Completed 58/58` 后回传 **diffgr-results.tar.gz**。只负责部分任务时用相同的 `--tasks` 汇总，核对已完成数量。若缺任务，按输出的编号重新提交。请保留服务器上的 `best.pth` 和 `last.pth`。

- `summary.csv` 为全组汇总，带 `--tasks` 的部分汇总写入 `subset.csv`。包含最佳轮、验证 WS、测试 Recall@5/10、NDCG@5/10、参数量和 SID 哈希。指标为小数，展示百分数时乘以 100。
- `runs/full/seed2026/<任务名>/` 下的 `config.json` 是实际配置，`epoch_*.json` 是逐轮记录，`result.json` 是最佳权重的测试结果。`smoke` 产物不会计入正式汇总。

[查看实验设置、样本和选模细节](experiments/README.md) · [查看任务定义](experiments/protocol.py) · [查看数据校验值](experiments/inputs/manifest.json)

---

<details>
<summary>早期版本的训练说明（独立入口，58 项任务请用上文）</summary>

# DiffGR:DiffGRM消融和自回归迁移

## 方法

### DiffGRM

```text
tiger_standard                 标准 causal AR 基线
diff_guided                    MSP 最低置信度优先的嵌套 MASK
diff_msp_single                单个 MSP MASK view
diff_ddm_random                一个随机 MASK view
diff_ddm_random4               四个独立随机 MASK view
diff_random_nested             随机顺序的 1/2/3/4 层嵌套 view
diff_ddm_random4_repeated      同一个随机 MASK 重复四次
diff_ddm_fixed_count4          固定遮挡 1/2/3/4 个位置
diff_fixed_ltr                 推理固定 d1->d2->d3->d4
diff_candidate_matched         近似匹配 TIGER 的 raw candidate 数
```

这组实验分别检查多 MASK 上下文、MASK 深度覆盖、重复计算、解码顺序和候选预算。

### TIGER 迁移

```text
tiger_fourview_repeat          四个完全相同的干净 causal AR view，view_mean
tiger_causal_mask_equal4       前三个 view 随机遮挡 1/2/3 个历史 token，第四个为完整 AR view，四视图等权
```

两种迁移都保持 TIGER 的右移输入、causal attention 和左到右 beam search。随机 MASK 只遮挡历史输入，不会让模型看到未来位置；推理阶段不使用 MASK。

## 公平性边界

Beauty、Sports and Outdoors、Toys and Games 使用相同 SID 数据流程；默认 seed 为 `2024, 2025, 2026`。指标为 SID-level Recall/NDCG：

```text
Weighted Score = 0.2 * Recall@10 + 0.8 * NDCG@10
```

两类模型共享 history encoder、aligned decoder 主干和 SID 配置，但 DiffGRM 的任意位置 MASK/CPD 与 TIGER 的 causal AR/LTR 搜索本身是研究变量。

结果可以支持“独立 MASK 上下文和深度覆盖可能是主要收益来源”

## 安装和数据

```bash
conda create -n diffgr-core python=3.10 -y
conda activate diffgr-core
pip install -r requirements.txt
python download_datasets.py --categories Sports_and_Outdoors Beauty Toys_and_Games
```


## 运行示例

先检查命令而不训练：

```bash
SEED=2024 DRY_RUN=1 bash scripts/run_core_method.sh beauty diff_guided
SEED=2024 DRY_RUN=1 bash scripts/run_core_method.sh beauty tiger_fourview_repeat
SEED=2024 DRY_RUN=1 bash scripts/run_core_method.sh beauty tiger_causal_mask_equal4
```

正式运行 DiffGRM Guided：

```bash
CUDA_VISIBLE_DEVICES=0 SEED=2024 \
bash scripts/run_core_method.sh beauty diff_guided
```

运行四个相同 view 的 TIGER：

```bash
CUDA_VISIBLE_DEVICES=0 SEED=2024 \
bash scripts/run_core_method.sh beauty tiger_fourview_repeat
```

运行前三个随机 MASK-context 的 TIGER：

```bash
CUDA_VISIBLE_DEVICES=0 SEED=2024 \
bash scripts/run_core_method.sh beauty tiger_causal_mask_equal4
```

可将 `beauty` 替换为 `sports` 或 `toys`。

## Dispatcher 与配置覆盖

`scripts/run_core_method.sh` 只是统一启动器：它把方法名转换成模型名和命令行参数，不包含新的训练算法。配置覆盖顺序是：

```text
genrec/default.yaml
→ dataset/config.yaml
→ model/config.yaml
→ configs/diffgrm_<dataset>_repro.yaml
→ dispatcher 中的命令行参数
```

因此，直接改 YAML 会生效，但只对没有被 dispatcher 显式传入的字段生效。例如：

- 改 Beauty 配置里的 `lr`，运行 `diff_guided` 会生效；
- 改 YAML 里的 `masking_strategy`，运行 `diff_guided` 不会生效，因为 dispatcher 明确传入了 `--masking_strategy=guided`；
- 改 YAML 里的普通 beam 配置，标准 `diff_guided` 会读取；`diff_candidate_matched` 会使用它自己的匹配预算覆盖值；

需要临时换一份配置时，可以通过 `CONFIG` 指定：

```bash
CONFIG=configs/diffgrm_beauty_repro.yaml \
SEED=2024 bash scripts/run_core_method.sh beauty diff_guided
```

## 目录

```text
genrec/       DiffGRM、TIGER、共享 decoder、数据集和训练代码
configs/      Beauty/Sports/Toys reproduction 配置
scripts/      唯一的核心实验 dispatcher
```



</details>

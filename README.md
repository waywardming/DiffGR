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


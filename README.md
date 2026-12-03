# CIFAR-10 图像分类 —— 当代人工智能 作业三

用 PyTorch 在 CIFAR-10 上从零训练一个三阶段 VGG 式 CNN，最终模型宽度 96、参数量 258 万，
。仓库同时包含消融、宽度扫描、学习率策略与预训练架构迁移探索的完整实验代码。

## 环境

Python ≥ 3.10。`torch` / `torchvision` 需按机器 CUDA 版本单独安装：

```bash
nvidia-smi       # 查看驱动支持的 CUDA 版本

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# 纯 CPU 环境用：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

装完自检，会打印显卡信息以及开启/关闭混合精度时的单步耗时：

```bash
python scripts/check_env.py
```

实验使用 Python 3.11 + torch 2.8.0（CUDA 12.8）+ 单张 Tesla V100-SXM2-16GB。
没有 GPU 也能跑，把 `train.device` 设为 `cpu` 即可，只是慢得多。

## 数据

CIFAR-10 需要放在 `data/` 下，torchvision 期望的结构是 `data/cifar-10-batches-py/`。

推荐在[cifer10数据集快速下载](https://gitcode.com/open-source-toolkit/94ecd)

训练/验证划分在首次运行时生成并缓存到 `data/splits_seed42_val0.10.json`，此后所有实验共用同一划分。

## 复现实验

一个脚本跑完报告里的全部实验：

```bash
bash scripts/reproduce.sh                 # 全部，单卡 V100 约 4 小时
bash scripts/reproduce.sh width final     # 只跑指定分组
bash scripts/reproduce.sh smoke           # 1 轮冒烟测试，约 1 分钟
```

| 分组 | 内容 | 对应报告 | 用时 |
|---|---|---|---|
| `smoke` | 1 轮训练，验证代码与数据通路 | — | 1 min |
| `ablation` | 参照组、去增强、去 BN、去 Dropout、80 轮对照 | 第 4 节 | 35 min |
| `lr` | 余弦退火、四档固定学习率、80 轮带早停 | 第 5 节 | 20 min |
| `width` | 宽度 32 至 256 共 7 组 | 第 3 节 | 50 min |
| `final` | 宽度 96、80 轮的最终模型 + 误分类分析 | 第 6 节 | 10 min |
| `transfer` | ResNet-18、MobileNetV3、ViT 的迁移对比共 12 组 | 第 7 节 | 2 h |

每组都基于 `configs/gpu.yaml`，只通过 `--set` 覆盖差异项，覆盖内容会写进该 run 的 `config.json`。

只跑单个实验时直接用训练入口：

```bash
python -m src.train --config configs/gpu.yaml \
  --set model.width=128 \
  --set train.scheduler.pct_start=0.1 \
  --set train.early_stopping.enabled=false \
  --set output.run_name=width/128
```

训练结束终端会打印 `TEST_ACCURACY=`、`BEST_VAL_ACC=`、`RUN_DIR=` 三行，完整结果在
`outputs/<run_name>/test_metrics.json`。误分类分析单独运行：

```bash
python -m src.analyze --run outputs/final_w96_e80
```

## 绘图

训练与分析的图由 `src/train.py` 和 `src/analyze.py` 自动产出，包括训练曲线、混淆矩阵、每类准确率、错误样本网格和可靠性图，不需要额外操作。

报告里另外四张图要单独画，它们都读 `outputs/` 下的 run 目录，默认写到 `graph/`。

```bash
# 宽度扫描：横轴取对数，读同目录下所有 run 的 config.json 判断宽度
python scripts/plot_width_sweep.py --runs outputs/width --out graph/width_sweep.png

# 学习率走势：从 run 的 config.json 重建 OneCycleLR，再与 metrics.csv 记录的每轮 lr 对照
python scripts/plot_lr_schedule.py --run outputs/abl_ref40 --out graph/lr_schedule.png

# 三合一评估图：混淆矩阵（只取计数版）+ 高置信度错误样本 + 可靠性图
python scripts/compose_eval_panel.py --run outputs/final_w96_e80 --out graph/eval_panel.png

# t-SNE：先提取 layer4 之后的 512 维特征，再降维绘图
python scripts/extract_features.py --runs outputs/transfer --device cuda
python scripts/plot_feature_space.py --features-dir reports/features \
  --out reports/figs/feature_space_resnet.png
```

`compose_eval_panel.py` 依赖 `src.analyze` 生成的 `analysis/` 目录，所以要先对同一个 run 跑一次误分类分析。前三个脚本都有 `--out`，可以改输出位置。

## 目录

```
src/                训练、数据、模型、评估、绘图、误分类分析
configs/            baseline.yaml / gpu.yaml，以及 configs/transfer/ 下的迁移实验配置
scripts/            reproduce.sh 全量复现，download_cifar10.py 数据下载，check_env.py 环境自检
                    其余为报告插图脚本：plot_width_sweep / plot_lr_schedule / compose_eval_panel
                    extract_features + plot_feature_space（t-SNE）/ summarize_transfer
data/               数据集（不进版本库）
outputs/            每次运行的产物（不进版本库）
```

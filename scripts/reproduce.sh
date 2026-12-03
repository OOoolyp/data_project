#!/usr/bin/env bash
# 复现报告中全部实验。
#
#   bash scripts/reproduce.sh                # 全部，单张 V100 约 4 小时
#   bash scripts/reproduce.sh width final    # 只跑指定组
#   bash scripts/reproduce.sh smoke          # 1 轮冒烟测试，约 1 分钟
#
# 分组与报告章节的对应：
#   ablation  第 4 节 消融实验（表 4）
#   lr        第 5 节 学习率策略
#   width     第 3 节 宽度扫描（表 4 / 图 2）
#   final     第 6 节 最终模型 + 误分类分析
#   transfer  第 7 节 预训练架构迁移
#
# 产物按 run_name 写入 outputs/，每次运行前请确认目标目录不存在，
# 否则 src.utils.make_run_dir 会自动加 _r1 后缀。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TORCH_HOME="${TORCH_HOME:-$ROOT/.cache/torch}"

MAIN=configs/gpu.yaml
TRANSFER=configs/transfer

train() {
    local cfg="$1"; shift
    echo
    echo "=============================================================="
    echo "==> $(basename "$cfg") $*"
    echo "=============================================================="
    python -m src.train --config "$cfg" "$@"
}

# ---------------------------------------------------------------------------
# 冒烟测试：确认代码与数据通路正常
# ---------------------------------------------------------------------------
group_smoke() {
    train "$MAIN" \
        --set train.epochs=1 \
        --set train.early_stopping.enabled=false \
        --set output.run_name=smoke
}

# ---------------------------------------------------------------------------
# 第 4 节 消融实验
# 参照组为宽度 64、40 轮（configs/gpu.yaml 默认值）
# ---------------------------------------------------------------------------
group_ablation() {
    train "$MAIN" \
        --set output.run_name=abl_ref40

    train "$MAIN" \
        --set data.augmentation=false \
        --set output.run_name=abl_no_aug

    # 去掉 BN 后 lr=0.1 会发散，必须降到 0.01，否则测到的是训练崩溃
    train "$MAIN" \
        --set model.use_bn=false \
        --set train.optimizer.lr=0.01 \
        --set output.run_name=abl_no_bn

    train "$MAIN" \
        --set model.dropout=0.0 \
        --set output.run_name=abl_no_dropout

    # 80 轮对照：预热比例同步改为 0.1，保持 8 轮预热
    train "$MAIN" \
        --set train.epochs=80 \
        --set train.scheduler.pct_start=0.1 \
        --set train.early_stopping.enabled=false \
        --set output.run_name=abl_ref80

    train "$MAIN" \
        --set model.dropout=0.0 \
        --set train.epochs=80 \
        --set train.scheduler.pct_start=0.1 \
        --set train.early_stopping.enabled=false \
        --set output.run_name=abl_no_dropout_80
}

# ---------------------------------------------------------------------------
# 第 5 节 学习率策略
# 表中 "OneCycle 峰值 0.1" 与 "OneCycle 80 轮 无早停" 两行分别复用
# 消融组的 abl_ref40 与 abl_ref80，此处不重复跑。
# ---------------------------------------------------------------------------
group_lr() {
    train "$MAIN" \
        --set train.scheduler.name=cosine \
        --set train.early_stopping.enabled=false \
        --set output.run_name=lr_cosine

    for lr in 0.01 0.02 0.05 0.1; do
        train "$MAIN" \
            --set "train.optimizer.lr=${lr}" \
            --set train.scheduler.name=none \
            --set train.early_stopping.patience=5 \
            --set "output.run_name=lr_fixed_${lr}_es"
    done

    # 早停与 OneCycle 冲突：第 40 轮误判为收敛
    train "$MAIN" \
        --set train.epochs=80 \
        --set train.scheduler.pct_start=0.1 \
        --set output.run_name=lr_oncycle80_es
}

# ---------------------------------------------------------------------------
# 第 3 节 宽度扫描，均为 40 轮、预热 4 轮、关闭早停
# ---------------------------------------------------------------------------
group_width() {
    for w in 32 80 128 160 192 224 256; do
        train "$MAIN" \
            --set "model.width=${w}" \
            --set train.scheduler.pct_start=0.1 \
            --set train.early_stopping.enabled=false \
            --set "output.run_name=width/${w}"
    done
}

# ---------------------------------------------------------------------------
# 第 6 节 最终模型（宽度 96、80 轮）与测试集分析
# ---------------------------------------------------------------------------
group_final() {
    train "$MAIN" \
        --set model.width=96 \
        --set train.epochs=80 \
        --set train.scheduler.pct_start=0.1 \
        --set train.early_stopping.enabled=false \
        --set output.run_name=final_w96_e80

    python -m src.analyze --run outputs/final_w96_e80
}

# ---------------------------------------------------------------------------
# 第 7 节 预训练架构迁移
# t1..t9 各自的配置在 configs/transfer/ 下，另补两组 30 轮对照
# ---------------------------------------------------------------------------
group_transfer() {
    local cfgs=(
        t1_resnet18_scratch
        t2_resnet18_linear
        t3_resnet18_finetune
        t4_resnet18_random_linear
        t5_mobilenet_finetune
        t5b_mobilenet_32
        t6_resnet18_layer4
        t7_resnet18_stem3
        t8_resnet18_224
        t9_vit_b16_224
    )
    for c in "${cfgs[@]}"; do
        train "${TRANSFER}/${c}.yaml"
    done

    # 原生 stem + 32×32，隔离改 stem 的单独贡献
    train "${TRANSFER}/t3_resnet18_finetune.yaml" \
        --set model.stem=native \
        --set output.run_name=t3b_native32

    # 插值到 224 跑满 30 轮，与上面两组对齐训练预算
    train "${TRANSFER}/t8_resnet18_224.yaml" \
        --set train.epochs=30 \
        --set output.run_name=t8b_224_30ep
}

# ---------------------------------------------------------------------------

run_group() {
    case "$1" in
        smoke)    group_smoke ;;
        ablation) group_ablation ;;
        lr)       group_lr ;;
        width)    group_width ;;
        final)    group_final ;;
        transfer) group_transfer ;;
        *) echo "未知分组: $1" >&2
           echo "可选: smoke ablation lr width final transfer" >&2
           exit 2 ;;
    esac
}

if [ "$#" -eq 0 ]; then
    for g in smoke ablation lr width final transfer; do
        run_group "$g"
    done
else
    for g in "$@"; do
        run_group "$g"
    done
fi

echo
echo "全部完成。每个 run 的结果见 outputs/<run_name>/test_metrics.json"

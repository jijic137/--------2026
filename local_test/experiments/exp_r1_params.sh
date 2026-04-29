#!/bin/bash
# ============================================================
# Round 1: 参数优化实验
# 改动: focal_alpha=0.75, warmup_epochs=3, dropout_rate=0.05,
#        reinit_cardinality_threshold=10000, grad_clip_norm=5.0
# ============================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

python3 -u "${PROJECT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --warmup_epochs 3 \
    --dropout_rate 0.05 \
    --reinit_sparse_after_epoch 1 \
    --reinit_cardinality_threshold 10000 \
    --grad_clip_norm 5.0 \
    --num_workers 8 \
    "$@"

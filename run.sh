#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ========================================
#  数据分析 (训练前自动运行, 失败不影响训练)
#  结果: data_analysis.json + 控制台输出
# ========================================
(
    DATA_DIR="${TRAIN_DATA_PATH:-${SCRIPT_DIR}/data}"
    SCHEMA_PATH="${DATA_DIR}/schema.json"
    OUTPUT_DIR="${TRAIN_LOG_PATH:-${SCRIPT_DIR}/logs}"
    mkdir -p "$OUTPUT_DIR"

    # Helper: find script (server flattens dirs, local uses tools/)
    _find_script() {
        if [ -f "${SCRIPT_DIR}/$1" ]; then
            echo "${SCRIPT_DIR}/$1"
        elif [ -f "${SCRIPT_DIR}/tools/$1" ]; then
            echo "${SCRIPT_DIR}/tools/$1"
        else
            echo ""
        fi
    }

    # Auto-generate schema if not present
    if [ ! -f "$SCHEMA_PATH" ]; then
        SCHEMA_INPUT=$(ls "$DATA_DIR"/*.parquet 2>/dev/null | head -1)
        GEN_SCHEMA=$(_find_script "generate_schema.py")
        if [ -n "$SCHEMA_INPUT" ] && [ -n "$GEN_SCHEMA" ]; then
            echo "[analyze] Generating schema from $SCHEMA_INPUT..."
            python3 -u "$GEN_SCHEMA" "$SCHEMA_INPUT" -o "$SCHEMA_PATH" || true
        fi
    fi

    if [ -f "$SCHEMA_PATH" ]; then
        ANALYZE_SCRIPT=$(_find_script "analyze_full_data.py")
        if [ -z "$ANALYZE_SCRIPT" ]; then
            echo "[analyze] WARNING: analyze_full_data.py not found"
        else
            echo "[analyze] Running data analysis..."
            ANALYZE_OUTPUT="${OUTPUT_DIR}/data_analysis.json"
            CKPT_OUTPUT="${TRAIN_CKPT_PATH:-${SCRIPT_DIR}/ckpt}/data_analysis.json"
            python3 -u "$ANALYZE_SCRIPT" \
                --data_dir "$DATA_DIR" \
                --schema_path "$SCHEMA_PATH" \
                --output_dir "$OUTPUT_DIR" \
                --sample 100000 || echo "[analyze] WARNING: analysis failed, continuing"
            # Also copy to ckpt dir as backup
            if [ -f "$ANALYZE_OUTPUT" ]; then
                mkdir -p "$(dirname "$CKPT_OUTPUT")"
                cp "$ANALYZE_OUTPUT" "$CKPT_OUTPUT" 2>/dev/null || true
                echo "[analyze] Saved to: $ANALYZE_OUTPUT"
                echo "[analyze] Backup:   $CKPT_OUTPUT"
            fi
            echo "[analyze] Done."
        fi
    else
        echo "[analyze] WARNING: no schema, skipping"
    fi
) || true

# ========================================
#  PCVRHyFormer 训练入口 (服务器)
#  所有可调参数均在此列出, 方便修改
# ========================================

python3 -u "${SCRIPT_DIR}/train.py" \
    `# ====== 训练 ======` \
    --batch_size 512 \
    --num_epochs 999 \
    --patience 5 \
    --lr 1e-4 \
    --seed 42 \
    --use_amp \
    `# ====== 数据 ======` \
    --num_workers 8 \
    --buffer_batches 10 \
    --train_ratio 1.0 \
    --valid_ratio 0.1 \
    --seq_max_lens "seq_a:512,seq_b:512,seq_c:512,seq_d:2048" \
    --log_dense \
    --use_time_buckets \
    --eval_every_n_steps 0 \
    `# ====== 模型架构 ======` \
    --d_model 128 \
    --emb_dim 64 \
    --num_queries 2 \
    --num_hyformer_blocks 3 \
    --num_heads 4 \
    --seq_encoder_type longer \
    --seq_top_k 512 \
    --seq_causal \
    --hidden_mult 4 \
    --dropout_rate 0.01 \
    --action_num 1 \
    --rank_mixer_mode full \
    --per_token_ffn True \
    `# ====== 损失函数 ======` \
    --loss_type focal \
    --focal_alpha 0.2 \
    --focal_gamma 2.0 \
    --label_smoothing 0.0 \
    `# ====== 梯度 ======` \
    --grad_clip_norm 5.0 \
    `# ====== LR 调度 ======` \
    --warmup_epochs 3 \
    `# ====== 稀疏优化器 (Adagrad) ======` \
    --sparse_lr 0.05 \
    --sparse_weight_decay 0.0 \
    --reinit_sparse_after_epoch 1 \
    --reinit_cardinality_threshold 0 \
    `# ====== Embedding 控制 ======` \
    --emb_skip_threshold 1000000 \
    --seq_id_threshold 50000 \
    --hash_size 100000 \
    `# ====== NS Tokenizer ======` \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --ns_groups_json "" \
    "$@"

# ========================================
#  可选参数 (需要时取消注释, 加到上面 "$@" 之前)
# ========================================
# --seq_encoder_type swiglu           # 无注意力的轻量编码器
# --seq_encoder_type longer           # Top-K 压缩编码器 (配合 --seq_top_k --seq_causal)
# --seq_causal                        # 序列因果掩码 (仅 longer 编码器)
# --use_rope                          # 开启 RoPE 位置编码
# --rope_base 10000.0                 # RoPE 基频
# --use_amp                           # FP16 混合精度
# --rank_mixer_mode ffn_only          # RankMixer 仅 FFN, 无 token mixing
# --rank_mixer_mode none              # 关闭 RankMixer
# ---- 损失函数选择 ----
# --loss_type bce                     # BCE 损失
# --loss_type focal                   # Focal Loss (当前)
# --loss_type asl                     # Asymmetric Focal Loss
# --label_smoothing 0.1               # 标签平滑 (bce/focal 可用, asl 忽略)
# --asl_gamma_pos 1.0                 # ASL 正样本 gamma (仅 asl)
# --asl_gamma_neg 4.0                 # ASL 负样本 gamma (仅 asl)
# --asl_threshold 0.05                # ASL 难负例阈值 (仅 asl)
# ---- 编码器 / Tokenizer / 其他 ----
# --ns_tokenizer_type group           # GroupNSTokenizer, 需配合 --ns_groups_json
# --no_log_dense                      # 关闭 user_dense 的 log1p 变换
# --no_time_buckets                   # 关闭时间分桶

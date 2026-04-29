#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ========================================
#  PCVRHyFormer 训练入口 (服务器)
#  所有可调参数均在此列出, 方便修改
# ========================================

python3 -u "${SCRIPT_DIR}/train.py" \
    `# ====== 训练 ======` \
    --batch_size 1024 \
    --num_epochs 999 \
    --patience 5 \
    --lr 1e-4 \
    --seed 42 \
    --use_amp \
    `# ====== 数据 ======` \
    --num_workers 16 \
    --buffer_batches 20 \
    --train_ratio 1.0 \
    --valid_ratio 0.1 \
    --seq_max_lens "seq_a:512,seq_b:512,seq_c:512,seq_d:1024" \
    --log_dense \
    --use_time_buckets \
    --eval_every_n_steps 0 \
    `# ====== 模型架构 ======` \
    --d_model 96 \
    --emb_dim 64 \
    --num_queries 2 \
    --num_hyformer_blocks 3 \
    --num_heads 4 \
    --seq_encoder_type swiglu \
    --hidden_mult 4 \
    --dropout_rate 0.01 \
    --seq_top_k 50 \
    --action_num 1 \
    --rank_mixer_mode full \
    `# ====== 损失函数 ======` \
    --loss_type focal \
    --focal_alpha 0.12 \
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
    --seq_id_threshold 10000 \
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

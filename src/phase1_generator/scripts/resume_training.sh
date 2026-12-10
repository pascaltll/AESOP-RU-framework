#!/bin/bash
# -*- coding: utf-8 -*-

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# --- CONFIGURACIÓN PROYECTO 10% DE DATOS ---
DATA_ROOT="processed_data/ru-paraphrase-NMT-Leipzig-MASK-EXP_10"
BASE_MODEL="sn4kebyt3/ru-bart-large"

# Credenciales de Comet ML
export COMET_API_KEY="d9I6nCchD7WvERsLUr64f7izh"
export COMET_PROJECT_NAME="AESOP_EXPERIMENTO_10_PORCIENTO"
export COMET_WORKSPACE="pascaltll"

# --- FUNCIÓN DE EJECUCIÓN LIMPIA ---
run_training_clean() {
    local BASE_EXP_NAME=$1
    local MAX_SRC=$2
    local MAX_TGT=$3
    local MASK_PROB=$4
    local SEED=$5
    local INPUT_DIR="$DATA_ROOT/non-exemplar/full"
    local EXP_NAME="${BASE_EXP_NAME}_seed_${SEED}"
    local OUTPUT_DIR="./results/bart-$EXP_NAME"

    echo "====================================================================="
    echo "🚀 INICIANDO ENTORNO: $EXP_NAME (Semilla: $SEED)"
    echo "====================================================================="

    accelerate launch train_custom_mask.py \
        --model_name_or_path "$BASE_MODEL" \
        --train_file "$INPUT_DIR/train.source" \
        --target_file "$INPUT_DIR/train.target" \
        --val_source_file "$INPUT_DIR/val.source" \
        --val_target_file "$INPUT_DIR/val.target" \
        --output_dir "$OUTPUT_DIR" \
        --run_name "run-$EXP_NAME" \
        --mask_probability "$MASK_PROB" \
        --seed $SEED \
        --num_train_epochs 4 \
        --per_device_train_batch_size 2 \
        --per_device_eval_batch_size 4 \
        --gradient_accumulation_steps 4 \
        --learning_rate 5e-5 \
        --weight_decay 0.01 \
        --warmup_steps 200 \
        --optim "adamw_8bit" \
        --fp16 True \
        --logging_dir "$OUTPUT_DIR/logs" \
        --logging_steps 50 \
        --eval_strategy "epoch" \
        --save_strategy "epoch" \
        --save_total_limit 1 \
        --load_best_model_at_end True \
        --metric_for_best_model "eval_loss" \
        --greater_is_better False \
        --predict_with_generate False \
        --prediction_loss_only True \
        --max_source_length $MAX_SRC \
        --max_target_length $MAX_TGT \
        --report_to "comet_ml" \
        --do_train \
        --do_eval \
        --push_to_hub False

    echo "  --> 🧪 Evaluando $EXP_NAME en Test Set..."
    python Mi_evaluate_final.py \
        --model_path "$OUTPUT_DIR" \
        --test_source "$INPUT_DIR/test.source" \
        --test_target "$INPUT_DIR/test.target" \
        --output_dir "$OUTPUT_DIR/evaluation_results" \
        --experiment_name "$EXP_NAME" \
        --max_src $MAX_SRC \
        --max_tgt $MAX_TGT \
        --batch_size 1

    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
}

# =====================================================================
# 🔥 COLA DE TRABAJO RESTANTE
# =====================================================================

# 1. Terminar el bloque 05 (ejecutando solo la semilla 2026 que faltaba)
run_training_clean "full_custom_mask_05" 592 408 "0.05" 2026

# 2. Bloque 09 completo (Semillas 42, 100, 2026)
for SEED in 42 100 2026; do 
    run_training_clean "full_custom_mask_09" 592 408 "0.09" $SEED
done

# 3. Bloque 29 completo (Semillas 42, 100, 2026)
for SEED in 42 100 2026; do 
    run_training_clean "full_custom_mask_29" 592 408 "0.29" $SEED
done

# 4. Bloque 49 completo (Semillas 42, 100, 2026)
for SEED in 42 100 2026; do 
    run_training_clean "full_custom_mask_49" 592 408 "0.49" $SEED
done

echo "🎉 ¡TODOS LOS EXPERIMENTOS PENDIENTES HAN TERMINADO CON ÉXITO! 🎉"

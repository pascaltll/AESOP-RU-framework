#!/bin/bash
# -*- coding: utf-8 -*-

# Habilitar manejo eficiente de memoria en PyTorch para evitar OOM
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# --- CONFIGURACIÓN GENERAL ---
# Apuntamos a la carpeta del 10% de los datos
DATA_ROOT="processed_data/ru-paraphrase-NMT-Leipzig-MASK-EXP_10"
BASE_MODEL="sn4kebyt3/ru-bart-large"

# Credenciales de Comet ML
export COMET_API_KEY="d9I6nCchD7WvERsLUr64f7izh"
export COMET_PROJECT_NAME="AESOP_EXPERIMENTO_10_PORCIENTO"
export COMET_WORKSPACE="pascaltll"

# --- FUNCIÓN DE ENTRENAMIENTO MULTI-SEMILLA ---
run_training() {
    local BASE_EXP_NAME=$1
    local MAX_SRC=$2
    local MAX_TGT=$3
    local MASK_PROB=$4

    # Usamos explícitamente la carpeta "full" (árboles completos)
    local INPUT_DIR="$DATA_ROOT/non-exemplar/full"

    echo "====================================================================="
    echo "🚀 INICIANDO BLOQUE: $BASE_EXP_NAME (Probabilidad Mask: $MASK_PROB)"
    echo "📂 Datos Base: $INPUT_DIR"
    echo "====================================================================="

    # BUCLE DE 3 REPETICIONES (Rigor Científico para el Average/Std Dev)
    for SEED in 42 100 2026; do
        local EXP_NAME="${BASE_EXP_NAME}_seed_${SEED}"
        local OUTPUT_DIR="./results/bart-$EXP_NAME"

        echo "  --> 🔄 Ejecutando Semilla: $SEED | Destino: $OUTPUT_DIR"

        # 3. EJECUCIÓN DE ENTRENAMIENTO (Rápido y protegido contra OOM)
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

        # 4. EVALUACIÓN AUTOMÁTICA FINAL (En Test Set con Beam Search)
        echo "  --> 🧪 Evaluando $EXP_NAME en Test Set..."
        # Usamos batch_size=1 para poder usar Beam Search=4 sin saturar la VRAM
        python Mi_evaluate_final.py \
            --model_path "$OUTPUT_DIR" \
            --test_source "$INPUT_DIR/test.source" \
            --test_target "$INPUT_DIR/test.target" \
            --output_dir "$OUTPUT_DIR/evaluation_results" \
            --experiment_name "$EXP_NAME" \
            --max_src $MAX_SRC \
            --max_tgt $MAX_TGT \
            --batch_size 1

        echo "  --> 🧹 Limpiando memoria de la GPU para la siguiente semilla..."
        python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
    done
    echo "---------------------------------------------------------------------"
}

# --- COLA DE EXPERIMENTOS (Longitudes optimizadas: 592 / 408) ---
# Formato: run_training "NOMBRE" MAX_SRC MAX_TGT "PROBABILIDAD_MASK"

# Baseline
run_training "full_baseline_00" 592 408 "0.0"

# Nivel Bajo
run_training "full_custom_mask_03" 592 408 "0.03"
run_training "full_custom_mask_05" 592 408 "0.05"

# Nivel Medio
run_training "full_custom_mask_09" 592 408 "0.09"
run_training "full_custom_mask_29" 592 408 "0.29"

# Nivel Alto
run_training "full_custom_mask_49" 592 408 "0.49"

echo "🎉 ¡TODAS LAS REPETICIONES DEL EXPERIMENTO (10%) HAN TERMINADO CON ÉXITO! 🎉"

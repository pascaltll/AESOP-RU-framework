#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# =============================================================================
# МФТИ — Магистерская диссертация — Фаза 1 — Автоматический раннер
# ЛАНЧЕР С ПОДДЕРЖКОЙ ДОЗАПИСИ ДЛЯ ОСТАВШИХСЯ МАСОК (eta = 65%, 81%, 97%).
# =============================================================================

set -uo pipefail

# === КРЕДЕНЦИАЛЫ COMET ML (Идентичные вашему первому скрипту) ===
export COMET_API_KEY="d9I6nCchD7WvERsLUr64f7izh"
export COMET_PROJECT_NAME="AESOP_EXPERIMENTO_10_PORCIENTO"
export COMET_WORKSPACE="pascaltll"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ============ CONFIGURACIÓN DE RUTAS E INFRAESTRUCTURA ============
SCRIPT="train_custom_mask.py"
EVAL_SCRIPT="Mi_evaluate_final.py"
BASE_MODEL="sn4kebyt3/ru-bart-large"

DATA_ROOT="processed_data/ru-paraphrase-NMT-Leipzig-MASK-EXP_10/non-exemplar/full"
TRAIN_SRC="$DATA_ROOT/train.source"
TRAIN_TGT="$DATA_ROOT/train.target"
VAL_SRC="$DATA_ROOT/val.source"
VAL_TGT="$DATA_ROOT/val.target"

OUT_BASE="./results"               # Mantiene la coherencia de guardado en results/
SUMMARY="results/summary_phase1.csv"
LOG_DIR="logs"

# ============ HIPERPARÁMETROS EXACTOS (Garantizan Comparabilidad) ============
EPOCHS=4
TRAIN_BS=2                         # Lote ultraligero para evitar OOM
GRAD_ACC=4                         # Simula un batch efectivo de 8 (2x4)
EVAL_BS=4
LR=5e-5
WD=0.01
WARMUP=200
MAXSRC=592
MAXTGT=408

# Flags obligatorios alineados con tu arquitectura de 2025
EXTRA_ARGS="--fp16 True --optim adamw_8bit --eval_strategy epoch --save_strategy epoch --save_total_limit 1 --load_best_model_at_end True --metric_for_best_model eval_loss --greater_is_better False --predict_with_generate False --prediction_loss_only True"

# === Configuración de la Cola de Trabajo ===
ETAS=(0.65 0.81 0.97)
SEEDS=(42 100 2026)                # Primero semilla 42, luego 100 y 2026
STOP_ON_FAIL=1                     # Detener el bucle completo si un entrenamiento truena
# =============================================================================

mkdir -p "$LOG_DIR" "$(dirname "$SUMMARY")"
if [ ! -f "$SUMMARY" ]; then
    echo "seed,eta,bertscore_f1,rougel,bleu,tree_f1,status" > "$SUMMARY"
fi

# Función auxiliar para convertir el decimal de eta a entero para los nombres de carpetas
pct () { python3 -c "print(int(round(float($1)*100)))"; }

run_one () {
    local seed="$1" eta="$2"
    local p; p=$(pct "$eta")
    
    # Formato de nombre idéntico al esquema de tu servidor
    local tag="full_custom_mask_${p}_seed_${seed}"
    local out="$OUT_BASE/bart-$tag"
    local log="$LOG_DIR/${tag}.log"
    
    # Control de Idempotencia: Si ya existe el token DONE, saltamos la ejecución
    if [ -f "$out/DONE" ]; then
        echo "✅ [OMITIDO] [$tag] ya procesado con éxito anteriormente."
        return 0
    fi

    echo ""
    echo "====================================================================="
    echo "🚀 INICIANDO PIPELINE: $tag (η = ${p}%, Seed: $seed)"
    echo "====================================================================="
    echo "📝 Registro de logs en vivo: $log"

    # Invocación distribuida mediante Accelerate
    accelerate launch "$SCRIPT" \
        --model_name_or_path "$BASE_MODEL" \
        --train_file "$TRAIN_SRC" --target_file "$TRAIN_TGT" \
        --val_source_file "$VAL_SRC" --val_target_file "$VAL_TGT" \
        --mask_probability "$eta" \
        --max_source_length "$MAXSRC" --max_target_length "$MAXTGT" \
        --output_dir "$out" \
        --run_name "run-$tag" \
        --seed "$seed" \
        --do_train --do_eval \
        --num_train_epochs "$EPOCHS" \
        --per_device_train_batch_size "$TRAIN_BS" \
        --per_device_eval_batch_size "$EVAL_BS" \
        --gradient_accumulation_steps "$GRAD_ACC" \
        --learning_rate "$LR" \
        --weight_decay "$WD" \
        --warmup_steps "$WARMUP" \
        --logging_dir "$out/logs" \
        --logging_steps 50 \
        --push_to_hub False \
        $EXTRA_ARGS \
        2>&1 | tee "$log"

    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        echo "❌ [ERROR CRÍTICO] [$tag] falló con código de salida $rc"
        echo "$seed,$eta,,,,,FAILED" >> "$SUMMARY"
        if [ "$STOP_ON_FAIL" -eq 1 ]; then exit "$rc"; fi
        return "$rc"
    fi

    # === EJECUCIÓN DEL SCRIPT EVALUADOR INDEPENDIENTE ===
    echo "  --> 🧪 Evaluando $tag en el conjunto de test independiente..."
    python "$EVAL_SCRIPT" \
        --model_path "$out" \
        --test_source "$DATA_ROOT/test.source" \
        --test_target "$DATA_ROOT/test.target" \
        --output_dir "$out/evaluation_results" \
        --experiment_name "$tag" \
        --max_src "$MAXSRC" \
        --max_tgt "$MAXTGT" \
        --batch_size 1

    # === EXTRACCIÓN AUTOMÁTICA DE MÉTRICAS HACIA EL REPORTE CSV ===
    python3 - "$out" "$seed" "$eta" "$SUMMARY" << 'PY'
import json, sys, os
out_dir, seed, eta, summary_file = sys.argv[1:5]

# Intentamos localizar el reporte generado por tu script Mi_evaluate_final.py
eval_json = os.path.join(out_dir, "evaluation_results", "metrics.json")
# Fallback al archivo nativo del trainer si el anterior no existe
if not os.path.exists(eval_json):
    eval_json = os.path.join(out_dir, "eval_results.json")

d = json.load(open(eval_json)) if os.path.exists(eval_json) else {}

def grab(sub):
    for k, v in d.items():
        if sub in k.lower():
            # Formatea a dos decimales si es flotante
            return round(v * 100, 2) if isinstance(v, float) and v < 1.0 else round(v, 2)
    return ""

row = [
    seed, 
    eta, 
    grab("bertscore_f1") or grab("bertscore"), 
    grab("rougel"), 
    grab("bleu"), 
    grab("tree_f1") or grab("parseval"), 
    "OK"
]

with open(summary_file, "a") as fh:
    fh.write(",".join(str(x) for x in row) + "\n")
print(f"  💾 Métricas consolidadas con éxito en: {summary_file}")
PY

    # Creamos el token de confirmación de éxito
    touch "$out/DONE"
    echo "✅ [COMPLETADO] $tag finalizado de forma limpia."
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
}

# ---- INTERCEPTOR DE ARGUMENTOS (Modo semilla única) ----
if [ "$#" -ge 1 ]; then
    SEEDS=("$1")
    echo "🎯 [MODO REANUDACIÓN] Filtrando exclusivamente para la semilla: $1"
fi

# ---- BUCLE PRINCIPAL DE CÓMPUTO ----
for seed in "${SEEDS[@]}"; do
    echo "====================================================================="
    echo "                  ⏳ PROCESANDO BLOQUE SEED $seed                    "
    echo "====================================================================="
    for eta in "${ETAS[@]}"; do
        run_one "$seed" "$eta"
    done
    echo "====================================================================="
    echo "              🎉 BLOQUE SEED $seed COMPLETADO CON ÉXITO              "
    echo "====================================================================="
done

echo ""
echo "📈 Resumen consolidado actual del Tablero ($SUMMARY):"
echo "---------------------------------------------------------------------"
column -t -s, "$SUMMARY" 2>/dev/null || cat "$SUMMARY"

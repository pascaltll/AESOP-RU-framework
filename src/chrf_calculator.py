# -*- coding: utf-8 -*-
import os
import sys
import re

try:
    import sacrebleu
except ImportError:
    print("❌ SacreBLEU no está instalado en este entorno conda. Intenta ejecutarlo activando tu entorno virtual.")
    sys.exit(1)

# Asegurar codificación UTF-8 en la terminal de la Asus
sys.stdout.reconfigure(encoding='utf-8')

# Definición de las rutas oficiales de los experimentos (Seed 42)
experiments = {
    "0%": "results/bart-full_baseline_00_seed_42/evaluation_results/full_baseline_00_seed_42_examples.txt",
    "3%": "results/bart-full_custom_mask_03_seed_42/evaluation_results/full_custom_mask_03_seed_42_examples.txt",
    "5%": "results/bart-full_custom_mask_05_seed_42/evaluation_results/full_custom_mask_05_seed_42_examples.txt",
    "9%": "results/bart-full_custom_mask_09_seed_42/evaluation_results/full_custom_mask_09_seed_42_examples.txt",
    "29%": "results/bart-full_custom_mask_29_seed_42/evaluation_results/full_custom_mask_29_seed_42_examples.txt"
}

def clean_prediction(text):
    """Lógica robusta de limpieza para remover el prefijo sintáctico flotante З)"""
    text = text.strip()
    # Remover artefactos conocidos de extracción al inicio de la frase
    text = re.sub(r'^[ЗЗППТФКБХСМГД]\s*\)\s*', '', text)
    return text.strip()

print("=====================================================================")
print("📊 COMPUTANDO chrF++ GLOBAL A NIVEL DE DATASET (FУНДАМЕНТАЛЬНЫЙ АНАЛИЗ)")
print("=====================================================================")

for eta, path in experiments.items():
    if not os.path.exists(path):
        print(f"⚠️ Archivo no encontrado para η = {eta}: {path}")
        continue
        
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Separar los 827 bloques de ejemplos
    blocks = content.split("----------------------------------------")
    
    hypotheses = []
    references = []
    
    for block in blocks:
        lines = block.strip().split("\n")
        ref_text = None
        pred_text = None
        
        for line in lines:
            if line.startswith("REF:"):
                ref_text = line.replace("REF:", "").strip()
            elif line.startswith("PRED:"):
                pred_text = line.replace("PRED:", "").strip()
                
        # Almacenar solo si el par está completo
        if ref_text is not None and pred_text is not None:
            hypotheses.append(clean_prediction(pred_text))
            references.append(ref_text)
            
    if hypotheses:
        # Calcular el score global del corpus con los parámetros por defecto de sacrebleu
        chrf_score = sacrebleu.corpus_chrf(hypotheses, [references]).score
        print(f"✅ η = {eta:<5} | pares procesados = {len(hypotheses)} | Corpus chrF++ = {chrf_score:.2f}%")
    else:
        print(f"❌ No se pudieron extraer pares válidos para η = {eta}")

print("=====================================================================")

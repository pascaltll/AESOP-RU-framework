# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация — Фаза 2
Автоматическое извлечение данных для Case Study (Рис. 3) и расчет реальных метрик.
"""

import os
import sys

# Forzar codificación UTF-8 para evitar errores de consola en servidores Linux
sys.stdout.reconfigure(encoding='utf-8')

try:
    import sacrebleu
    from rouge_score import rouge_scorer
except ImportError:
    print("❌ Error: Instala las librerías necesarias ejecutando:")
    print("   pip install sacrebleu rouge-score")
    sys.exit(1)

ORIG_PATH = "data/test_clean_g1.txt"
FILES = {
    "0%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_baseline_00.txt",
    "3%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_03.txt",
    "9%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_09.txt",
    "29%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_29.txt"
}

def cargar_lineas(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f]

def main():
    orig_lines = cargar_lineas(ORIG_PATH)
    if not orig_lines:
        print(f"❌ No se encontró el archivo original en {ORIG_PATH}")
        return

    # Cargar las paráfrasis generadas
    paras_dict = {}
    for k, path in FILES.items():
        paras_dict[k] = cargar_lineas(path)

    print("=" * 85)
    print("🔬 PIPELINE DE EXTRACCIÓN REAL PARA EL CASE STUDY SINTÁCTICO (МФТИ)")
    print("=" * 85)

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    contador = 0

    for idx, orig in enumerate(orig_lines):
        words = orig.split()
        # Filtro de longitud ideal: entre 7 y 11 palabras para un árbol LaTeX compacto
        if 7 <= len(words) <= 11:
            # Verificar que la línea exista en todas las escalas de paráfrasis
            valid = True
            for k, lines in paras_dict.items():
                if idx >= len(lines) or not lines[idx].strip() or lines[idx] == ".":
                    valid = False
            
            if not valid:
                continue

            contador += 1
            print(f"\n🔥 [CANDIDATO REAL #{contador} | Línea del archivo: {idx}]")
            print(f"   🟢 ORIG (X): {orig}")
            print("-" * 85)
            print(f"   {'Escala':<10} | {'Métrica R-L':<12} | {'Métrica chrF++':<14} | {'Texto de la Paráfrasis Real'}")
            print("-" * 85)

            for eta, lines in paras_dict.items():
                hyp = lines[idx]
                
                # Calcular ROUGE-L local (F1-score)
                r_scores = scorer.score(orig, hyp)
                rouge_l = r_scores['rougeL'].fmeasure * 100
                
                # Calcular chrF++ local
                chrf = sacrebleu.sentence_chrf(hyp, [orig]).score

                print(f"   🟡 η = {eta:<5} | {rouge_l:10.2f}% | {chrf:12.2f}% | {hyp}")
            print("=" * 85)

            if contador >= 2: # Extraemos los 2 mejores candidatos para elegir el más elegante
                break

if __name__ == "__main__":
    main()

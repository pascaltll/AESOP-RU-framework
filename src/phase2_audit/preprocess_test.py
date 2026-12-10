#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация — Фаза 2 (Шаг 2.1)
Preprocesamiento Estricto de los Moldes de Test usando el Parser Local Aislado en CPU.
"""

import os
import sys
import re
import random
from tqdm import tqdm

# Forzar la inclusión de las rutas locales prioritarias
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ds_to_ps")))
sys.path.append(os.path.abspath("."))

from helper.utils import russian_parsetree_extractor

DIR_DATA = "./data"
OUT_DIR  = "./data/prompts_estructurados"
AESOP_SEPARATOR = "##SEP##"

CONFIGS = [
    ("baseline_00", 0.0), ("mask_03", 0.03), ("mask_05", 0.05),
    ("mask_09", 0.09),   ("mask_29", 0.29), ("mask_49", 0.49),
    ("mask_65", 0.65),   ("mask_81", 0.81), ("mask_97", 0.97)
]

def mask_syntax_in_source(text, mask_token, mask_prob):
    parts = text.split(f" {AESOP_SEPARATOR} ")
    if len(parts) < 2: return text

    def mask_tree_string(tree_str):
        tag_pattern = r'\([А-ЯA-Z]+'
        def replace_match(match):
            if random.random() < mask_prob:
                return f"({mask_token}"
            return match.group(0)
        return re.sub(tag_pattern, replace_match, tree_str)

    masked_parts = [parts[0], parts[1]]
    if len(parts) > 2:
        masked_parts.append(mask_tree_string(parts[2]))
    return f" {AESOP_SEPARATOR} ".join(masked_parts)

def leer_lineas(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def main():
    random.seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Inicializar el extractor (ejecutará el pipeline nativo para CPU que configuramos en utils.py)
    parser_sintactico = russian_parsetree_extractor()

    for genero in ["g1", "g2"]:
        input_file = os.path.join(DIR_DATA, f"test_clean_{genero}.txt")
        if not os.path.exists(input_file):
            print(f"⚠️ Archivo no encontrado: {input_file}")
            continue
        
        print(f"\n📋 Procesando Texto Plano para Género {genero.upper()}...")
        frases = leer_lineas(input_file)
        
        tmp_txt = f"tmp_{genero}.txt"
        with open(tmp_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(frases) + "\n")
            
        _, trees_completos = parser_sintactico.run(tmp_txt)
        if os.path.exists(tmp_txt):
            os.remove(tmp_txt)
        
        for cfg_name, prob in CONFIGS:
            output_lines = []
            for frase, árbol in zip(frases, trees_completos):
                base_prompt = f"{frase} {AESOP_SEPARATOR} {árbol} {AESOP_SEPARATOR} {árbol}"
                prompt_final = mask_syntax_in_source(base_prompt, "<mask>", prob)
                output_lines.append(prompt_final)
                
            out_file = os.path.join(OUT_DIR, f"{genero}_{cfg_name}.source")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write("\n".join(output_lines) + "\n")
            print(f"   ✅ Guardado prompt estructurado para η={prob*100:>2}% -> {out_file}")

    print("\n🏁 ¡PROCESAMIENTO SINTÁCTICO COMPLETADO CON FIDELIDAD ABSOLUTA!")

if __name__ == "__main__":
    main()

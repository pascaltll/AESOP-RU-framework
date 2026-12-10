#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация — Фаза 2
Test Interactivo Puro — Formato Exacto In-Distribution con Envoltura de Raíz (ПРД).
"""

import os
import sys
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from helper.utils import russian_parsetree_extractor, deleaf

MODEL_PATH = "../results/bart-full_baseline_00_seed_42"
AESOP_SEPARATOR = "##SEP##"

def wrap_in_distribution(tree_str):
    """Envuelve el árbol en la raíz (ПРД ...) y le añade el nodo (ЗП .) exigido por el dataset"""
    tree_str = tree_str.strip()
    # Si ya viene formateado de utils, aseguramos la estructura idéntica a train.source
    if tree_str.startswith("(ОСН"):
        return f"(ПРД {tree_str} (ЗП .))"
    return tree_str

def extract_paraphrase(text):
    """Extrae el texto plano que viene después del token especial ##SEP##"""
    if AESOP_SEPARATOR in text:
        try:
            return text.rsplit(AESOP_SEPARATOR, 1)[1].strip()
        except:
            return text
    return text

def main():
    transformers.logging.set_verbosity_error()
    print("=" * 75)
    print("🔬 VERIFICACIÓN SATORI — ENVOLTURA ESTRICTA (ПРД) + ANCLAJE DE IDIOMA")
    print("=" * 75)

    # 1. Cargar Parser
    parser = russian_parsetree_extractor()

    # 2. Cargar Tokenizer y Modelo puro con Idioma Forzado
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
    tokenizer.src_lang = "ru_RU"
    
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to("cpu")
    model.eval()
    print("   ✅ Red ruBART y Tokenizer anclados en 'ru_RU' de manera exitosa.")

    # 3. Frase de prueba
    frase_input = "Листья имеют длину от 2 до 9 см."
    print(f"\n📝 3. Frase original ingresada: '{frase_input}'")

    # 4. Extraer Árboles
    tmp_file = "tmp_interactivo.txt"
    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(frase_input + "\n")
    pure_trees, full_trees = parser.run(tmp_file)
    if os.path.exists(tmp_file):
        os.remove(tmp_file)

    # Aplicar envoltura estricta para emular train.source
    tree_ruso_full = wrap_in_distribution(full_trees[0])
    tree_ruso_pure = deleaf(tree_ruso_full)

    print(f"\n🌲 Árbol Fuente con Envoltura: {tree_ruso_full}")
    print(f"🌲 Árbol Objetivo Deshojado:   {tree_ruso_pure}")

    # 5. Prompt Compacto definitivo
    prompt_final = f"{frase_input}{AESOP_SEPARATOR}{tree_ruso_full}{AESOP_SEPARATOR}{tree_ruso_pure}"
    print(f"\n🧩 Prompt definitivo enviado a ruBART:\n   {prompt_final}")

    # 6. Inferencia Neuronal
    inputs = tokenizer([prompt_final], return_tensors="pt", truncation=True, max_length=640)
    forced_id = tokenizer.lang_code_to_id["ru_RU"]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_id,
            max_length=256,
            num_beams=4,
            early_stopping=True
        )

    raw_output = tokenizer.decode(outputs[0], skip_special_tokens=False)
    clean_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    paraphrase_final = extract_paraphrase(raw_output)

    print("\n" + "═" * 75)
    print("🚨 OUTPUT LOG DE SALIDA (repr):")
    print("─" * 75)
    print(repr(raw_output))
    print("═" * 75)
    print("✨ PARÁFRASIS CRUDA EXTRAÍDA:")
    print("─" * 75)
    print(f"👉 '{paraphrase_final}'")
    print("═" * 75 + "\n")

if __name__ == "__main__":
    main()

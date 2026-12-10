#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация — Фаза 2
Generación Masiva Concurrente: Corrección de Aislamiento de Entorno Multi-GPU.
"""

import os
import sys
import time
import torch
import torch.multiprocessing as mp
import transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ds_to_ps")))
sys.path.append(os.path.abspath("."))

from helper.utils import russian_parsetree_extractor, deleaf

DATA_DIR = "./data"
OUTPUT_DIR = "./textos_parafraaseados_mBART"
AESOP_SEPARATOR = "##SEP##"

CHECKPOINTS = {
    "baseline_00": "../results/bart-full_baseline_00_seed_42",
    "mask_03": "../results/bart-full_custom_mask_03_seed_42",
    "mask_05": "../results/bart-full_custom_mask_05_seed_42",
    "mask_09": "../results/bart-full_custom_mask_09_seed_42",
    "mask_29": "../results/bart-full_custom_mask_29_seed_42",
    "mask_49": "../results/bart-full_custom_mask_49_seed_42",
    "mask_65": "../results/bart-full_custom_mask_65_seed_42",
    "mask_81": "../results/bart-full_custom_mask_81_seed_42",
    "mask_97": "../results/bart-full_custom_mask_97_seed_42"
}

def wrap_in_distribution(tree_str):
    tree_str = tree_str.strip()
    if tree_str.startswith("(ОСН"):
        return f"(ПРД {tree_str} (ЗП .))"
    return tree_str

def clean_paraphrase(raw_text):
    if AESOP_SEPARATOR in raw_text:
        try:
            return raw_text.rsplit(AESOP_SEPARATOR, 1)[1].strip()
        except:
            return raw_text
    return raw_text

class io_bar_dummy:
    def update(self, n): pass
    def close(self): pass

def worker_genero(gpu_id, model_name, model_path, g_name, g_path):
    """
    Worker ejecutado en un entorno de hardware aislado nativamente desde el arranque.
    """
    transformers.logging.set_verbosity_error()
    
    # Al estar aislado desde el arranque, 'cuda' mapeará directamente a la tarjeta asignada
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Inicializar componentes de forma segura
    parser = russian_parsetree_extractor()
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    tokenizer.src_lang = "ru_RU"
    
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    model.eval()
    
    forced_id = tokenizer.lang_code_to_id["ru_RU"]
    
    with open(g_path, "r", encoding="utf-8") as f:
        lineas = [line.strip() for line in f if line.strip()]
        
    output_file = f"{OUTPUT_DIR}/{g_name}_parafrasis_{model_name}.txt"
    tmp_file = f"tmp_loop_gpu_{gpu_id}.txt"
    
    desc_str = f"   [{model_name.upper()} ➔ GPU {gpu_id}]"
    
    with open(output_file, "w", encoding="utf-8") as out_f:
        for oracion in tqdm(lineas, desc=desc_str, ncols=90, position=gpu_id, leave=False):
            
            with open(tmp_file, "w", encoding="utf-8") as t_f:
                t_f.write(oracion + "\n")
                
            pure_trees, full_trees = parser.run(tmp_file, progress_bar=io_bar_dummy())
            
            tree_src = wrap_in_distribution(full_trees[0])
            tree_tgt = tree_src if model_name == "baseline_00" else deleaf(tree_src)
            
            prompt = f"{oracion}{AESOP_SEPARATOR}{tree_src}{AESOP_SEPARATOR}{tree_tgt}"
            inputs = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=640).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_id,
                    max_length=256,
                    num_beams=4,
                    early_stopping=True
                )
                
            decoded_raw = tokenizer.decode(outputs[0], skip_special_tokens=False)
            parrafo_limpio = clean_paraphrase(decoded_raw)
            parrafo_limpio = parrafo_limpio.replace("</s>", "").strip()
            
            out_f.write(parrafo_limpio + "\n")
            
    if os.path.exists(tmp_file):
        os.remove(tmp_file)

def main():
    mp.set_start_method('spawn', force=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 75)
    print("🚀 INICIANDO GENERACIÓN PARALELA ASÍNCRONA: [G1 ➔ GPU 0] || [G2 ➔ GPU 1]")
    print("=" * 75)
    
    lote_g1 = f"{DATA_DIR}/test_clean_g1.txt"
    lote_g2 = f"{DATA_DIR}/test_clean_g2.txt"
    
    for model_name, model_path in CHECKPOINTS.items():
        if not os.path.exists(model_path):
            continue
            
        print(f"\n🧠 Distribuyendo Red ruBART: {model_name.upper()}...")
        
        # 🚀 LA CLAVE: Seteamos el entorno en el PADRE justo antes de inicializar cada proceso
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        p1 = mp.Process(target=worker_genero, args=(0, model_name, model_path, "Genero_1_Fenomeno", lote_g1))
        
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        p2 = mp.Process(target=worker_genero, args=(1, model_name, model_path, "Genero_2_Concepto", lote_g2))
        
        # Lanzamiento inmediato de los subprocesos con entornos aislados de origen
        p1.start()
        p2.start()
        
        # Esperar la sincronización de ambos bloques antes de pasar al siguiente modelo
        p1.join()
        p2.join()
        
        print(f"   💾 [COMPLETADO] Ambos géneros guardados para {model_name.upper()}")
        
    print("\n🏁 PIPELINE MULTI-GPU TERMINADO. Datos listos para la auditoría.")

if __name__ == "__main__":
    main()

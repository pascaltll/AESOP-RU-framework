# -*- coding: utf-8 -*-
import os
import sys
import re
import json
import torch
import numpy as np
from tqdm import tqdm
from nltk.tree import Tree
from zss import simple_distance, Node
from transformers import AutoModelForSeq2SeqLM, MBartTokenizer
import evaluate
import sacrebleu

# Configurar salida UTF-8
sys.stdout.reconfigure(encoding='utf-8')

# --- CONFIGURACIÓN DE RUTAS ---
SRC_FILE = "processed_data/ru-paraphrase-NMT-Leipzig-MASK-EXP_10/non-exemplar/full/val.source"
TGT_FILE = "processed_data/ru-paraphrase-NMT-Leipzig-MASK-EXP_10/non-exemplar/full/val.target"
AESOP_SEPARATOR = "##SEP##"

noise_levels = {
    "0%":  {"prob": 0.00, "paths": ["results/bart-full_baseline_00_seed_42", "results/bart-full_baseline_00_seed_100", "results/bart-full_baseline_00_seed_2026"]},
    "3%":  {"prob": 0.03, "paths": ["results/bart-full_custom_mask_03_seed_42", "results/bart-full_custom_mask_03_seed_100", "results/bart-full_custom_mask_03_seed_2026"]},
    "5%":  {"prob": 0.05, "paths": ["results/bart-full_custom_mask_05_seed_42", "results/bart-full_custom_mask_05_seed_100", "results/bart-full_custom_mask_05_seed_2026"]},
    "9%":  {"prob": 0.09, "paths": ["results/bart-full_custom_mask_09_seed_42", "results/bart-full_custom_mask_09_seed_100", "results/bart-full_custom_mask_09_seed_2026"]},
    "29%": {"prob": 0.29, "paths": ["results/bart-full_custom_mask_29_seed_42", "results/bart-full_custom_mask_29_seed_100", "results/bart-full_custom_mask_29_seed_2026"]}
}

# --- FUNCIONES DE AYUDA Y LIMPIEZA ---
def ptb_to_zss_node(nltk_tree):
    if isinstance(nltk_tree, Tree):
        zss_node = Node(nltk_tree.label())
        for child in nltk_tree:
            zss_node.addkid(ptb_to_zss_node(child))
        return zss_node
    return Node(str(nltk_tree))

def super_robust_parse(raw_str):
    start_idx = raw_str.find('(')
    end_idx = raw_str.rfind(')') + 1
    if start_idx == -1 or end_idx <= 0: return "(ПРД СИНТ)"
    tokens = re.findall(r'\(|\)|[А-Яа-яA-Za-z0-9_\-]+', raw_str[start_idx:end_idx])
    rebuilt, stack = ["(ПРД"], 1
    for i, t in enumerate(tokens):
        if t == '(':
            rebuilt.append("("); stack += 1
            if i + 1 < len(tokens) and tokens[i+1] in ['(', ')']: rebuilt.append("СИНТ")
        elif t == ')':
            if stack > 1: rebuilt.append(")"); stack -= 1
        else:
            clean_tag = re.sub(r'[^А-Яа-яA-Za-z0-9_\-]', '', t)
            if clean_tag: rebuilt.append(clean_tag)
    while stack > 0: rebuilt.append(")"); stack -= 1
    return " ".join(rebuilt).strip()

def clean_prediction(text):
    text = text.strip()
    if AESOP_SEPARATOR in text:
        text = text.split(AESOP_SEPARATOR)[-1].strip()
    else:
        try: text = re.split(r'\s*\)\)\)?\s*', text)[-1].strip()
        except: pass
    text = re.sub(r'^[ЗЗППТФКБХСМГД]\s*\)\s*', '', text)
    if (text.startswith('"') and text.endswith('"')) or (text.startswith('«') and text.endswith('»')):
        text = text[1:-1]
    return text.strip()

def mask_syntax_in_source(text, mask_token, mask_prob):
    parts = text.split(f" {AESOP_SEPARATOR} ")
    if len(parts) < 3 or mask_prob == 0.0: return text
    tag_pattern = r'\([А-ЯA-Z]+'
    def replace_match(match):
        return f"({mask_token}" if np.random.rand() < mask_prob else match.group(0)
    parts[2] = re.sub(tag_pattern, replace_match, parts[2])
    return f" {AESOP_SEPARATOR} ".join(parts)

# --- CARGA DE DATOS ---
print("📂 Cargando dataset de validación de Leipzig...")
with open(SRC_FILE, 'r', encoding='utf-8') as f:
    sources_raw = [line.strip().replace("<sep>", f" {AESOP_SEPARATOR} ") for line in f.readlines()]
with open(TGT_FILE, 'r', encoding='utf-8') as f:
    targets_raw = [line.strip().replace("<sep>", f" {AESOP_SEPARATOR} ") for line in f.readlines()]

# Cargar evaluadores oficiales
bertscore_metric = evaluate.load("bertscore")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"💻 Ejecutando inferencia masiva en: {device.upper()}")

global_results = {}

for eta, config in noise_levels.items():
    print(f"\n🚀 [PROCESANDO NIVEL DE RUIDO η = {eta}]")
    prob = config["prob"]
    
    seed_bertscores = []
    seed_chrscores = []
    seed_tedscores = []
    
    for path in config["paths"]:
        if not os.path.exists(path):
            print(f"   ⚠️ Checkpoint ausente: {path}")
            continue
        print(f"   📥 Cargando pesos del modelo: {path}...")
        
        tokenizer = MBartTokenizer.from_pretrained(path, src_lang="ru_RU", tgt_lang="ru_RU")
        model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
        model.eval()
        
        mask_token = tokenizer.mask_token if tokenizer.mask_token else "<mask>"
        
        # Preparar entradas con máscara sintáctica estocástica fija
        np.random.seed(42) # Fijar semilla para consistencia en la máscara del lote
        processed_sources = [mask_syntax_in_source(src, mask_token, prob) for src in sources_raw]
        
        hypotheses_text = []
        references_text = []
        ted_distances = []
        
        batch_size = 64
        for i in range(0, len(processed_sources), batch_size):
            batch_src = processed_sources[i:i+batch_size]
            batch_tgt = targets_raw[i:i+batch_size]
            
            inputs = tokenizer(batch_src, max_length=592, padding=True, truncation=True, return_tensors="pt").to(device)
            
            with torch.no_grad():
                generated_ids = model.generate(inputs["input_ids"], max_length=408, num_beams=4, early_stopping=True)
                
            decoded_preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
            for p_raw, t_raw in zip(decoded_preds, batch_src):
                # Extraer texto limpio
                clean_hyp = clean_prediction(p_raw)
                clean_ref = t_raw.split(AESOP_SEPARATOR)[0].strip()
                
                hypotheses_text.append(clean_hyp if clean_hyp else "empty")
                references_text.append(clean_ref)
                
                # Extraer y computar distancia de árboles (TED)
                try:
                    target_tree_str = t_raw.split(AESOP_SEPARATOR)[1].strip()
                    sanitized_gen_str = super_robust_parse(p_raw)
                    
                    t_tree = Tree.fromstring(target_tree_str)
                    g_tree = Tree.fromstring(sanitized_gen_str)
                    
                    dist = simple_distance(ptb_to_zss_node(t_tree), ptb_to_zss_node(g_tree))
                    ted_distances.append(dist)
                except:
                    ted_distances.append(30.0) # Penalización estándar por colapso
        
        # Cómputo de métricas para la semilla actual sobre el dataset completo
        bs_res = bertscore_metric.compute(predictions=hypotheses_text, references=references_text, lang="ru", rescale_with_baseline=False)
        seed_bertscores.append(np.mean(bs_res['f1']) * 100)
        
        chrf_score = sacrebleu.corpus_chrf(hypotheses_text, [references_text]).score
        seed_chrscores.append(chrf_score)
        seed_tedscores.append(np.mean(ted_distances))
        
        # Liberar memoria de GPU
        del model, tokenizer
        torch.cuda.empty_cache()
        
    # Calcular promedios y desviaciones estándar entre las 3 semillas
    if seed_bertscores:
        global_results[eta] = {
            "bs_mean": np.mean(seed_bertscores), "bs_std": np.std(seed_bertscores),
            "chrf_mean": np.mean(seed_chrscores), "chrf_std": np.std(seed_chrscores),
            "ted_mean": np.mean(seed_tedscores), "ted_std": np.std(seed_tedscores)
        }
        print(f"📊 [RESULTADO η = {eta}]")
        print(f"   └── BERTScore F1 : {global_results[eta]['bs_mean']:.2f}% ± {global_results[eta]['bs_std']:.2f}")
        print(f"   └── chrF++       : {global_results[eta]['chrf_mean']:.2f}% ± {global_results[eta]['chrf_std']:.2f}")
        print(f"   └── TED Promedio : {global_results[eta]['ted_mean']:.2f}  ± {global_results[eta]['ted_std']:.2f}")

print("\n" + "="*80)
print("📊 BLOQUE LATEX DEFINTIVO CON PROMEDIOS DE LAS 3 SEMILLAS (827 FRASES)")
print("="*80)
print(r"{\scriptsize")
print(r"\bgroup")
print(r"\renewcommand{\arraystretch}{1.25}")
print(r"\begin{tabularx}{\linewidth}{@{}l C C C@{}}")
print(r"\hline")
print(r"\textbf{Метрика корпуса (827 пар)} & \textbf{BERTScore F1 (\%)} & \textbf{chrF++ (\%)} & \textbf{TED (Среднее)} \\ \hline")
print(f"\\textbf{{0\\% (Базовый)}}  & {global_results['0%']['bs_mean']:.2f} \\pm {global_results['0%']['bs_std']:.2f} & {global_results['0%']['chrf_mean']:.2f} \\pm {global_results['0%']['chrf_std']:.2f} & {global_results['0%']['ted_mean']:.2f} \\pm {global_results['0%']['ted_std']:.2f} \\\\")
print(f"\\textbf{{3\\% (Эмпир.)}}   & {global_results['3%']['bs_mean']:.2f} \\pm {global_results['3%']['bs_std']:.2f} & {global_results['3%']['chrf_mean']:.2f} \\pm {global_results['3%']['chrf_std']:.2f} & {global_results['3%']['ted_mean']:.2f} \\pm {global_results['3%']['ted_std']:.2f} \\\\")
print(f"\\textbf{{5\\% (Эмпир.)}}   & {global_results['5%']['bs_mean']:.2f} \\pm {global_results['5%']['bs_std']:.2f} & {global_results['5%']['chrf_mean']:.2f} \\pm {global_results['5%']['chrf_std']:.2f} & {global_results['5%']['ted_mean']:.2f} \\pm {global_results['5%']['ted_std']:.2f} \\\\")
print(f"\\textbf{{9\\% (Эмпир.)}}   & {global_results['9%']['bs_mean']:.2f} \\pm {global_results['9%']['bs_std']:.2f} & {global_results['9%']['chrf_mean']:.2f} \\pm {global_results['9%']['chrf_std']:.2f} & {global_results['9%']['ted_mean']:.2f} \\pm {global_results['9%']['ted_std']:.2f} \\\\")
print(f"\\textbf{{29\\% (Эмпир.)}}  & {global_results['29%']['bs_mean']:.2f} \\pm {global_results['29%']['bs_std']:.2f} & {global_results['29%']['chrf_mean']:.2f} \\pm {global_results['29%']['chrf_std']:.2f} & {global_results['29%']['ted_mean']:.2f} \\pm {global_results['29%']['ted_std']:.2f} \\\\ \\hline")
print(r"\end{tabularx}")
print(r"\egroup}")
print("="*80)

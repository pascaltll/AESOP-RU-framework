#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация — Фаза 2 (Шаг 1/2)
Lanzador Oficial: Preprocesamiento + Fórmula de Exclusión + Soporte Multi-GPU (DataParallel).
"""

import os
import gc
import csv
import json
import time
import re
import torch
import razdel
import numpy as np
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed

# ============ CONFIGURACIÓN DE INGENIERÍA МФТИ ============
SEED       = 42
TEST_RATIO = 0.20  
THRESHOLD  = 0.50  
EPOCHS     = 4
TRAIN_BS   = 16      # 🚀 Duplicado de 8 a 16 para aprovechar las 2 GPUs en paralelo
EVAL_BS    = 32      # 🚀 Incrementado para acelerar la validación distribuida
LR         = 2e-5
MAX_LEN    = 512

DIR_DATA   = "./data"
ORIG_G1    = "Первый_жанр_исходная.txt"  
ORIG_G2    = "Второй_жанр_исходная.txt"  

MODELS_DIR = "./clasificadores_frozen"
OUT_DIR    = "./results"
PROGRESS_F = "./data/progress_tracker_fase2.json"
PERF_LOGS  = "./data/performance_logs_fase2.csv"

MODELS = {
    "RuBERT":      "DeepPavlov/rubert-base-cased",
    "mBERT":       "bert-base-multilingual-cased",
    "DistilmBERT": "distilbert-base-multilingual-cased",
    "RoBERTa":     "roberta-base",
    "ruGPT3":      "ai-forever/rugpt3small_based_on_gpt2",
    "GPT-2":       "gpt2",
    "OPT":         "facebook/opt-125m",
}
DECODERS = {"ruGPT3", "GPT-2", "OPT"}
# ==========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
for d in (MODELS_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

_tok_filter = AutoTokenizer.from_pretrained("DeepPavlov/rubert-base-cased", use_fast=False)

def calcular_similitud_mayoria_fiel(textos_test, textos_train, threshold, dev):
    if not textos_test or not textos_train:
        return np.ones(len(textos_test), dtype=bool)
        
    vectorizer = CountVectorizer(binary=True, token_pattern=r'(?u)\b\w+\b')
    vectorizer.fit(textos_test + textos_train)
    
    m_test = torch.from_numpy(vectorizer.transform(textos_test).toarray()).float().to(dev)
    m_train = torch.from_numpy(vectorizer.transform(textos_train).toarray()).float().to(dev)
    
    interseccion = torch.matmul(m_test, m_train.T)
    
    tamano_test = m_test.sum(dim=1).unsqueeze(1).clamp(min=1)
    tamano_train = m_train.sum(dim=1).unsqueeze(0).clamp(min=1)
    
    prop_test_en_train = interseccion / tamano_train
    prop_train_en_test = interseccion / tamano_test
    
    similitud = (prop_test_en_train > threshold) | (prop_train_en_test > threshold)
    interseccion_indices = similitud.any(dim=1)
    
    return (~interseccion_indices).cpu().numpy()

def segmentar_y_limpiar_fiel_tesis1(path_archivo):
    oraciones_limpias = []
    if not os.path.exists(path_archivo):
        return oraciones_limpias
    with open(path_archivo, "r", encoding="utf-8") as f:
        text = f.read()

    texto_limpio = re.sub(r'\.,', '. Ok999999999 ,', text)
    texto_limpio = re.sub(r'\.;', '. Ok999999999 ', texto_limpio)
    texto_limpio = re.sub(r'\. ([a-zа-я])', r'. Ok999999999 \1', texto_limpio)
    texto_limpio = re.sub(r'(\w)([А-Я])', r'\1. \2', texto_limpio)
    texto_sin_corchetes = re.sub(r'\[.*?\]', '', texto_limpio).strip()
    
    oraciones = [oracion.text for oracion in razdel.sentenize(texto_sin_corchetes)]
    
    for oracion in oraciones:
        oracion_limpia = re.sub(r'\s*Ok999999999', ' ', oracion).strip()
        if len(_tok_filter.encode(oracion_limpia, truncation=False)) >= 6:
            oraciones_limpias.append(oracion_limpia)
    return oraciones_limpias

def split_fijo(lst, ratio, seed):
    import random
    rng = random.Random(seed)
    idx = list(range(len(lst)))
    rng.shuffle(idx)
    n_test = int(round(len(lst) * ratio))
    test_idx = set(idx[:n_test])
    tr = [lst[i] for i in range(len(lst)) if i not in test_idx]
    te = [lst[i] for i in range(len(lst)) if i in test_idx]
    return tr, te

def make_ds(g1, g2, tok, is_decoder):
    tok.padding_side = "left" if is_decoder else "right"
    textos = g1 + g2
    labels = [0] * len(g1) + [1] * len(g2)
    enc = tok(textos, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))

def evaluar(model, ds):
    loader = DataLoader(ds, batch_size=EVAL_BS, shuffle=False)
    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for ids, att, lab in loader:
            out = model(ids.to(device), attention_mask=att.to(device))
            preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
            labs.extend(lab.numpy())
    return f1_score(labs, preds, average="macro")

def main():
    set_seed(SEED)
    
    # Detectar cantidad de hardware disponible
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"🧪 Lanzador Fase 2 — Hardware Detectado: [{num_gpus} GPUs disponibles]")

    print("\n🌲 1. Ejecutando extracción sintáctica Razdel...")
    g1_frases = segmentar_y_limpiar_fiel_tesis1(os.path.join(DIR_DATA, ORIG_G1))
    g2_frases = segmentar_y_limpiar_fiel_tesis1(os.path.join(DIR_DATA, ORIG_G2))

    print("✂️ 2. Creando partición base 80/20...")
    tr_g1, te_g1_cand = split_fijo(g1_frases, TEST_RATIO, SEED)
    tr_g2, te_g2_cand = split_fijo(g2_frases, TEST_RATIO, SEED)

    print("🧮 3. Aplicando fórmula de exclusión por similitud en GPU...")
    mask_g1 = calcular_similitud_mayoria_fiel(te_g1_cand, tr_g1, THRESHOLD, device)
    mask_g2 = calcular_similitud_mayoria_fiel(te_g2_cand, tr_g2, THRESHOLD, device)
    
    te_g1 = [texto for texto, keep in zip(te_g1_cand, mask_g1) if keep]
    te_g2 = [texto for texto, keep in zip(te_g2_cand, mask_g2) if keep]

    print(f"   📂 G1 (Fenómeno) — Train: {len(tr_g1)} | Test Filtrado: {len(te_g1)}")
    print(f"   📂 G2 (Concepto) — Train: {len(tr_g2)} | Test Filtrado: {len(te_g2)}")

    with open(os.path.join(DIR_DATA, "test_clean_g1.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(te_g1) + "\n")
    with open(os.path.join(DIR_DATA, "test_clean_g2.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(te_g2) + "\n")

    if os.path.exists(PROGRESS_F):
        with open(PROGRESS_F, 'r', encoding='utf-8') as f:
            progreso = json.load(f)
    else:
        progreso = {"completados": []}
        
    baseline_clean = {}

    for name, ckpt in MODELS.items():
        if name in progreso["completados"]:
            print(f"⏭️ {name} ya congelado en disco. Saltando...")
            continue

        is_dec = name in DECODERS
        start_time = time.time()

        try:
            tok = AutoTokenizer.from_pretrained(ckpt)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            set_seed(SEED)
            model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2)
            model.config.pad_token_id = tok.pad_token_id
            
            # Enviar el modelo base al dispositivo raíz
            model.to(device)

            # 🚀 ENVOLTURA DATA PARALLEL DEFINITIVA PARA USAR LAS DOS GPUS EN PARALELO
            if num_gpus > 1:
                print(f"\n🤖 Обучение модели: {name} ({ckpt}) 🚀 [DISTRIBUIDO EN {num_gpus} GPUs]")
                model = torch.nn.DataParallel(model)
            else:
                print(f"\n🤖 Обучение модели: {name} ({ckpt}) en [SINGLE-GPU]")

            ds_train = make_ds(tr_g1, tr_g2, tok, is_dec)
            ds_test = make_ds(te_g1, te_g2, tok, is_dec)

            loader = DataLoader(ds_train, batch_size=TRAIN_BS, shuffle=True)
            
            # Si se usa DataParallel, accedemos a los parámetros normalmente
            opt = AdamW(model.parameters(), lr=LR, weight_decay=0.01)

            model.train()
            for epoch in range(EPOCHS):
                for ids, att, lab in loader:
                    opt.zero_grad()
                    out = model(ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
                    
                    # DataParallel promedia las pérdidas automáticamente de los dos dispositivos
                    loss = out.loss.mean()
                    loss.backward()
                    opt.step()

            f1c = evaluar(model, ds_test) * 100
            baseline_clean[name] = round(f1c, 2)
            print(f"    ✅ Baseline Absoluto (Test Filtrado) macro-F1 = {f1c:6.2f}%")

            save_path = os.path.join(MODELS_DIR, name)
            
            # Al guardar, si usamos DataParallel extraemos el .module interno para no corromper el checkpoint
            if isinstance(model, torch.nn.DataParallel):
                model.module.save_pretrained(save_path)
            else:
                model.save_pretrained(save_path)
                
            tok.save_pretrained(save_path)

            end_time = time.time()
            
            with open(PERF_LOGS, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([name, round(end_time - start_time, 2), len(tr_g1) + len(tr_g2), f"{num_gpus}_gpus"])
                
            if name not in progreso["completados"]:
                progreso["completados"].append(name)
                with open(PROGRESS_F, 'w', encoding='utf-8') as f:
                    json.dump(progreso, f, indent=4)
                    
            print(f"    💾 Checkpoint inmutable guardado en: {save_path}")
            del model; gc.collect(); torch.cuda.empty_cache()

        except Exception as e:
            print(f"    ⚠️ Error crítico en {name}: {e}")
            continue

    with open(os.path.join(OUT_DIR, "baselines_clean.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "f1_clean_test"])
        for name in MODELS:
            w.writerow([name, baseline_clean.get(name, "Cargado desde Checkpoint")])

    print("\n🏁 ШАГ 1 ЗАВЕРШЕН. Todos los clasificadores estables e inmovilizados en /clasificadores_frozen.")

if __name__ == "__main__":
    main()

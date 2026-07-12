# -*- coding: utf-8 -*-
import os, sys, re
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')

# CORRECCIÓN: Apunta a todos los archivos reales de tu Fase 2 (Ajusta los nombres si varían)
FILES = {
    "Genre 1 — TEST  (Phase 2)": "data/test_clean_g1.txt",
    "Genre 2 — TEST  (Phase 2)": "data/test_clean_g2.txt",
    "Genre 1 — TRAIN (Phase 2)": "data/train_g1.txt", 
    "Genre 2 — TRAIN (Phase 2)": "data/train_g2.txt",
}

print("="*75)
print("📊 EXTRACCIÓN DE METRICAS REALES PARA TABLA 1")
print("="*75)

for name, path in FILES.items():
    if not os.path.exists(path):
        print(f"⚠️  No encontrado: {path}")
        continue
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    tc = [len(re.findall(r'\w+', l)) for l in lines]
    vocab = len(set(re.findall(r'\w+', " ".join(lines).lower())))
    print(f"📂 {name}")
    print(f"   Oraciones:        {len(lines)}")
    print(f"   Media tokens:     {np.mean(tc):.1f} ± {np.std(tc):.1f}")
    print(f"   Vocabulario único:{vocab}")
    print("-" * 75)

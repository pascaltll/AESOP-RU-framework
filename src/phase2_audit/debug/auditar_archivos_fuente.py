# -*- coding: utf-8 -*-
import os
import sys
import re
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

# Diccionario apuntando a los archivos fuente reales que listaste en tu terminal
RAW_FILES = {
    "Genre 1 (Phenomenon) - Raw Source": "Первый_жанр_исходная.txt",
    "Genre 2 (Concept) - Raw Source": "Второй_жанр_исходная.txt"
}

print("="*80)
print("🔬 PROCESAMIENTO DE TEXTOS ORIGINALES SIN PROCESAR (MIPT CORPUS)")
print("="*80)

for genre_name, filename in RAW_FILES.items():
    # Comprobar si está en el directorio actual o en data/
    path = filename
    if not os.path.exists(path):
        path = os.path.join("data", filename)
        if not os.path.exists(path):
            print(f"⚠️  No se encontró el archivo {filename} en el directorio actual ni en data/")
            continue

    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 1. Segmentación elemental de oraciones en ruso (. ! ?)
    # Evita romper en abreviaturas comunes como т.д., т.п., г.
    sentences = re.split(r'(?<!\bт)(?<!\bг)(?<!\bд)(?<=[.!?])\s+', raw_text)
    sentences = [s.strip() for s in sentences if len(re.findall(r'\w+', s)) > 2]

    # 2. Conteo de tokens por oración
    token_counts = [len(re.findall(r'\w+', s)) for s in sentences]
    
    # 3. Vocabulario único total del género
    all_words = re.findall(r'\w+', raw_text.lower())
    unique_vocab = len(set(all_words))

    print(f"📂 {genre_name}:")
    print(f"   ├── Oraciones totales estimadas: {len(sentences)}")
    print(f"   ├── Longitud media original:     {np.mean(token_counts):.1f} ± {np.std(token_counts):.1f} tokens")
    print(f"   ├── Rango de tokens (Min/Max):   {min(token_counts)} / {max(token_counts)}")
    print(f"   └── Vocabulario único total:     {unique_vocab} palabras únicas")
    print("-"*80)


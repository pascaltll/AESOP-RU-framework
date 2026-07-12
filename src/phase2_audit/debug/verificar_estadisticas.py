# -*- coding: utf-8 -*-
import os
import sys
import re

sys.stdout.reconfigure(encoding='utf-8')

# Configura las rutas correspondientes a tus archivos reales de la Fase 2
files_fase2 = {
    "Genre 1 (Phenomenon)": "data/test_clean_g1.txt",
}

def analizar_corpus():
    print("="*75)
    print("🔬 AUDITORÍA EN TIEMPO REAL: ESTADÍSTICOS DE LA FASE 2")
    print("="*75)
    
    for genre_name, path in files_fase2.items():
        if not os.path.exists(path):
            print(f"⚠️  Ruta no encontrada para {genre_name}: {path}")
            continue
            
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            
        total_sentences = len(lines)
        token_counts = [len(re.findall(r'\w+', line)) for line in lines]
        mean_length = np.mean(token_counts) if token_counts else 0
        std_length = np.std(token_counts) if token_counts else 0
        
        # Vocabulario único
        words = re.findall(r'\w+', " ".join(lines).lower())
        vocab_size = len(set(words))
        
        print(f"🔹 {genre_name}:")
        print(f"   ├── Oraciones encontradas: {total_sentences}")
        print(f"   ├── Longitud media (tokens): {mean_length:.1f} ± {std_length:.1f}")
        print(f"   └── Tamaño del vocabulario: {vocab_size} palabras únicas")
    print("="*75)

if __name__ == "__main__":
    import numpy as np
    analizar_corpus()

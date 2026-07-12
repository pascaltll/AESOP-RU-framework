#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FASE 2 — PASO 1.6: POST-PROCESAMIENTO LINGÜÍSTICO
Filtra y remueve basura estructural, paréntesis flotantes y remanentes sintácticos.
"""

import os
import re

ORIG_DIR = "./textos_parafraaseados_mBART"
NEW_DIR  = "./textos_parafraaseados_mBART_limpios"
os.makedirs(NEW_DIR, exist_ok=True)

def limpiar_basura_sintactica(texto):
    if not texto.strip():
        return ""
        
    # 1. Remover códigos de idioma residuales (ru_RU, en_XX, etc.)
    texto = texto.replace('ru_RU', ' ').replace('en_XX', ' ')
    texto = re.sub(r'\b[a-z]{2}_[A-Z]{2}\b', ' ', texto)
    
    # 2. Remover nodos sintácticos de apertura con sus paréntesis (ej: (ПРД, (ОСН, (ЗП)
    texto = re.sub(r'\([А-ЯЁA-Z\s\-]+', ' ', texto)
    
    # 3. Remover cualquier paréntesis residual de cierre o apertura flotante
    texto = texto.replace('(', ' ').replace(')', ' ')
    
    # 4. Remover palabras completas que estén en MAYÚSCULAS estrictas (ej: П, ОСП, СТ, РД)
    # Preserva palabras capitalizadas normales (ej: "Годымибег", "Промная")
    texto = re.sub(r'\b[А-ЯЁA-Z]+\b', ' ', texto)
    
    # 5. Limpiar guiones y caracteres de control huérfanos que queden flotando
    texto = re.sub(r'\s-\s', ' ', texto)
    texto = re.sub(r'-+', '-', texto)
    
    # 6. Colapsar espacios múltiples en uno solo
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    return texto

def main():
    print("=" * 75)
    # Citando las bases de datos originales del proyecto para el pipeline de procesamiento
    print("🧹 INICIANDO SANITIZACIÓN Y DESTILACIÓN DE TEXTO REAL (MFTI)")
    print("=" * 75)
    
    archivos = [f for f in os.listdir(ORIG_DIR) if f.endswith(".txt")]
    
    for archivo in archivos:
        path_orig = os.path.join(ORIG_DIR, archivo)
        path_nuevo = os.path.join(NEW_DIR, archivo)
        
        with open(path_orig, "r", encoding="utf-8") as f:
            lineas = f.readlines()
            
        lineas_limpias = [limpiar_basura_sintactica(ln) for ln in lineas]
        
        with open(path_nuevo, "w", encoding="utf-8") as f:
            for ln in lineas_limpias:
                f.write(ln + "\n")
                
        print(f"   ✅ Filtrado completo: {archivo} ➔ /textos_parafraaseados_mBART_limpios")

if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FASE 2 — INSPECTOR DE CALIDAD (QA CHECK)
Muestra la alineación de las oraciones originales frente a sus paráfrasis.
"""

import os

DATA_DIR = "./data"
PARA_DIR = "./textos_parafraaseados_mBART"

GENEROS = [
    {
        "nombre": "Género 1 (Fenómeno)",
        "original": f"{DATA_DIR}/test_clean_g1.txt",
        "parafrasis": [
            ("Baseline (0%)", f"{PARA_DIR}/Genero_1_Fenomeno_parafrasis_baseline_00.txt"),
            ("Máscara Ligera (9%)", f"{PARA_DIR}/Genero_1_Fenomeno_parafrasis_mask_09.txt"),
            ("Máscara Crítica (81%)", f"{PARA_DIR}/Genero_1_Fenomeno_parafrasis_mask_81.txt"),
        ]
    },
    {
        "nombre": "Género 2 (Concepto)",
        "original": f"{DATA_DIR}/test_clean_g2.txt",
        "parafrasis": [
            ("Baseline (0%)", f"{PARA_DIR}/Genero_2_Concepto_parafrasis_baseline_00.txt"),
            ("Máscara Ligera (9%)", f"{PARA_DIR}/Genero_2_Concepto_parafrasis_mask_09.txt"),
            ("Máscara Crítica (81%)", f"{PARA_DIR}/Genero_2_Concepto_parafrasis_mask_81.txt"),
        ]
    }
]

def cargar_lineas(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f]

def main():
    print("=" * 80)
    print("🔬 AUDITORÍA VISUAL DE PARÁFRASIS SINTÁCTICAS (MFTI - FASE 2)")
    print("=" * 80)

    for g in GENEROS:
        print(f"\n📁 {g['nombre'].upper()}")
        print("-" * 80)
        
        orig_lines = cargar_lineas(g["original"])
        if not orig_lines:
            print("  ⚠️ Archivo original no encontrado.")
            continue
            
        # Cargar archivos de paráfrasis
        paras_cargadas = []
        for tag, path in g["parafrasis"]:
            lines = cargar_lineas(path)
            paras_cargadas.append((tag, lines, path))
            
        # Validar consistencia de dimensiones (Conteo de líneas)
        print(f"📐 Verificación de longitud estricta:")
        print(f"   · Original: {len(orig_lines)} oraciones.")
        for tag, lines, path in paras_cargadas:
            status = "✅ OK" if len(lines) == len(orig_lines) else "❌ DESALINEADO"
            print(f"   · {tag}: {len(lines)} oraciones -> {status}")
        print("-" * 80)

        # Mostrar las 2 primeras muestras estructuradas
        num_muestras = min(2, len(orig_lines))
        for i in range(num_muestras):
            print(f"\n🔹 [Muestra #{i+1}]")
            print(f"   🟢 ORIG: {orig_lines[i]}")
            
            for tag, lines, _ in paras_cargadas:
                if i < len(lines):
                    print(f"   🟡 {tag:<20}: {lines[i]}")
                else:
                    print(f"   🔴 {tag:<20}: [LÍNEA FALTANTE]")
        print("=" * 80)

if __name__ == "__main__":
    main()

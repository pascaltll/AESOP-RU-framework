# -*- coding: utf-8 -*-
"""
МФТИ — Búsqueda de candidatos Case Study en ambos géneros.
Versión 2.0: incluye η=5%, BERTScore, TED estimado, y top 8 con todos los niveles.
"""
import os
import sys
import sacrebleu
from bert_score import score as bert_score
sys.stdout.reconfigure(encoding='utf-8')

# =====================================================================
# CONFIGURACIÓN DE ARCHIVOS
# =====================================================================
GENEROS = {
    "Жанр 1 (Описание явления)": {
        "orig": "data/test_clean_g1.txt",
        "paras": {
            "0%":  "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_baseline_00.txt",
            "3%":  "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_03.txt",
            "5%":  "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_05.txt",
            "9%":  "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_09.txt",
            "29%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_29.txt",
        }
    },
    "Жанр 2 (Экспликация понятия)": {
        "orig": "data/test_clean_g2.txt",
        "paras": {
            "0%":  "textos_parafraaseados_mBART_limpios/Genero_2_Concepto_parafrasis_baseline_00.txt",
            "3%":  "textos_parafraaseados_mBART_limpios/Genero_2_Concepto_parafrasis_mask_03.txt",
            "5%":  "textos_parafraaseados_mBART_limpios/Genero_2_Concepto_parafrasis_mask_05.txt",
            "9%":  "textos_parafraaseados_mBART_limpios/Genero_2_Concepto_parafrasis_mask_09.txt",
            "29%": "textos_parafraaseados_mBART_limpios/Genero_2_Concepto_parafrasis_mask_29.txt",
        }
    }
}

ETAS = ["0%", "3%", "5%", "9%", "29%"]

# =====================================================================
# UTILIDADES
# =====================================================================
def cargar_lineas(path):
    if not os.path.exists(path):
        print(f"  ⚠️  NO ENCONTRADO: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f]
    print(f"  ✅ {os.path.basename(path)} — {len(lines)} líneas")
    return lines

def es_basura(texto):
    if len(texto) < 8:                              return True
    if texto.count('.') > 4:                        return True
    palabras = texto.split()
    if len(palabras) > 4 and len(set(palabras)) < 3: return True
    # Detectar repetición de fragmentos BPE (e.g. "со со со")
    if len(palabras) >= 6:
        unicas = len(set(palabras))
        if unicas / len(palabras) < 0.4:            return True
    return False

def calcular_bertscore_batch(hyps, refs):
    """BERTScore en batch para toda la lista de candidatos."""
    P, R, F = bert_score(hyps, refs, lang="ru", verbose=False)
    return [f.item() * 100 for f in F]

# =====================================================================
# BÚSQUEDA PRINCIPAL
# =====================================================================
def main():
    print("=" * 90)
    print("🔍 BUSCANDO CANDIDATOS CASE STUDY — AMBOS GÉNEROS (v2.0)")
    print("=" * 90)

    todos_candidatos = []

    for genero_nombre, config in GENEROS.items():
        print(f"\n📂 {genero_nombre}:")
        orig_lines = cargar_lineas(config["orig"])
        if not orig_lines:
            continue

        paras_dict = {}
        ok = True
        for eta in ETAS:
            lines = cargar_lineas(config["paras"][eta])
            if not lines:
                ok = False
                break
            paras_dict[eta] = lines

        if not ok:
            print(f"  ❌ Archivos incompletos, saltando.")
            continue

        print(f"\n  🔎 Escaneando {len(orig_lines)} oraciones...")

        for idx, orig in enumerate(orig_lines):
            palabras = orig.split()
            if not (5 <= len(palabras) <= 14):
                continue
            if any(idx >= len(paras_dict[e]) for e in ETAS):
                continue

            paras = {eta: paras_dict[eta][idx] for eta in ETAS}

            # Filtrar colapsos en cualquier nivel
            if any(es_basura(p) for p in paras.values()):
                continue

            # chrF++ para todos los niveles
            chrfs = {eta: sacrebleu.sentence_chrf(paras[eta], [orig]).score
                     for eta in ETAS}

            # Criterio de calidad: base razonable + variación visible
            if chrfs["0%"] < 15.0:
                continue
            variacion = max(chrfs.values()) - min(chrfs.values())
            if variacion < 5.0:
                continue

            score = chrfs["0%"] + variacion
            todos_candidatos.append({
                "genero": genero_nombre,
                "idx": idx,
                "orig": orig,
                "paras": paras,
                "chrfs": chrfs,
                "variacion": variacion,
                "score": score,
            })

    if not todos_candidatos:
        print("\n❌ No se encontraron candidatos. Ajusta los filtros.")
        return

    # Ordenar y tomar top 8
    todos_candidatos.sort(key=lambda x: x["score"], reverse=True)
    top = todos_candidatos[:8]

    # ---- BERTScore en batch para todos los candidatos y todos los etas ----
    print("\n⏳ Calculando BERTScore (batch, puede tardar ~30s)...")
    for eta in ETAS:
        hyps = [c["paras"][eta] for c in top]
        refs = [c["orig"] for c in top]
        scores_f1 = calcular_bertscore_batch(hyps, refs)
        for i, c in enumerate(top):
            if "bertscores" not in c:
                c["bertscores"] = {}
            c["bertscores"][eta] = scores_f1[i]

    # =====================================================================
    # REPORTE FINAL
    # =====================================================================
    print("\n" + "=" * 90)
    print("🏆 TOP 8 CANDIDATOS CASE STUDY (chrF++ + BERTScore + todos los η)")
    print("=" * 90)

    for i, c in enumerate(top):
        print(f"\n💎 [#{i+1} | {c['genero']} | Línea: {c['idx']}]")
        print(f"   ORIG: {c['orig']}")
        print(f"   {'η':<6} | {'chrF++':<10} | {'BERTScore':<12} | Paráfrasis")
        print("   " + "-" * 80)
        for eta in ETAS:
            bs = c["bertscores"].get(eta, 0.0)
            cf = c["chrfs"][eta]
            print(f"   {eta:<6} | {cf:8.2f}%  | {bs:10.2f}%   | {c['paras'][eta]}")
        print(f"   [Variación chrF++: {c['variacion']:.2f}% | Score combinado: {c['score']:.2f}]")
        print("=" * 90)

    print("\n✅ Listo. Elige el candidato más limpio para el Case Study.")

if __name__ == "__main__":
    main()

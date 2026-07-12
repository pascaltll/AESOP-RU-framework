"""
pipeline_auditoria_v5.py
Cambios respecto a v4:
- 3 seeds por variante de masking → F1 promediado y con desviación estándar
- BERTScore calculado como métrica descriptiva (no como filtro)
- Stanza instanciado una sola vez con download_method=None
"""

import os
import sys
import gc
import re
import random
import torch
import stanza
import numpy as np
from tqdm import tqdm
from nltk.tree import Tree
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification

from ru_tree_parser import RussianTreeParser

G1_TEST_PATH    = "./data/test_clean_g1.txt"
G2_TEST_PATH    = "./data/test_clean_g2.txt"
CLASSIFIERS_DIR = "./clasificadores_frozen"
DECODERS        = {"ruGPT3", "GPT-2", "OPT"}

AESOP_SEPARATOR = "##SEP##"
SEP             = f" {AESOP_SEPARATOR} "
MASK_TOKEN      = "[MASK]"  # confirmado en processed_data/random_mask_XX/test.source

# 3 seeds por variante — promedio y std en el reporte final
AESOP_CHECKPOINTS = {
    "baseline": [
        "../results/bart-full_baseline_00_seed_42",
        "../results/bart-full_baseline_00_seed_100",
        "../results/bart-full_baseline_00_seed_2026",
    ],
    "mask_03": [
        "../results/bart-full_custom_mask_03_seed_42",
        "../results/bart-full_custom_mask_03_seed_100",
        "../results/bart-full_custom_mask_03_seed_2026",
    ],
    "mask_05": [
        "../results/bart-full_custom_mask_05_seed_42",
        "../results/bart-full_custom_mask_05_seed_100",
        "../results/bart-full_custom_mask_05_seed_2026",
    ],
    "mask_09": [
        "../results/bart-full_custom_mask_09_seed_42",
        "../results/bart-full_custom_mask_09_seed_100",
        "../results/bart-full_custom_mask_09_seed_2026",
    ],
    "mask_29": [
        "../results/bart-full_custom_mask_29_seed_42",
        "../results/bart-full_custom_mask_29_seed_100",
        "../results/bart-full_custom_mask_29_seed_2026",
    ],
}

random.seed(42)
np.random.seed(42)


# =====================================================================
# UTILIDADES
# =====================================================================

def cargar_lineas_limpias(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def clean_paraphrase(raw_text):
    text = raw_text.strip()
    for tok in ["<s>", "</s>", "<pad>"]:
        text = text.replace(tok, "")
    text = text.strip()
    if AESOP_SEPARATOR in text:
        paraphrase = text.split(AESOP_SEPARATOR)[-1].strip()
    else:
        try:
            paraphrase = re.split(r'\s*\)\)\)?\s*', text)[-1].strip()
        except:
            paraphrase = text
    if (paraphrase.startswith('"') and paraphrase.endswith('"')) or \
       (paraphrase.startswith('«') and paraphrase.endswith('»')):
        paraphrase = paraphrase[1:-1]
    return paraphrase.strip()

def calcular_bertscore_promedio(parafrasis, originales):
    """Calcula BERTScore F1 promedio — métrica descriptiva, no filtro."""
    try:
        from bert_score import score as bert_score
        _, _, F1 = bert_score(parafrasis, originales, lang='ru', verbose=False)
        return float(F1.mean())
    except Exception as e:
        print(f"      ⚠️ BERTScore no disponible: {e}")
        return None

def map_leaves_to_stanza(stanza_words, nltk_leaves):
    def clean(t):
        return ''.join(c for c in t.lower() if c.isalnum())
    stanza_clean = [clean(w) for w in stanza_words]
    nltk_clean   = [clean(w) for w in nltk_leaves]
    stanza_counts = {}
    stanza_ref = []
    for w in stanza_clean:
        if not w:
            stanza_ref.append(("", 0))
            continue
        stanza_counts[w] = stanza_counts.get(w, 0) + 1
        stanza_ref.append((w, stanza_counts[w]))
    nltk_counts = {}
    mapping = {}
    for n_idx, w in enumerate(nltk_clean):
        if not w:
            mapping[n_idx] = -1
            continue
        nltk_counts[w] = nltk_counts.get(w, 0) + 1
        occ = nltk_counts[w]
        found = False
        for s_idx, (sw, socc) in enumerate(stanza_ref):
            if sw == w and socc == occ:
                mapping[n_idx] = s_idx
                found = True
                break
        if not found:
            for s_idx, (sw, socc) in enumerate(stanza_ref):
                if sw and (w in sw or sw in w):
                    mapping[n_idx] = s_idx
                    found = True
                    break
        if not found:
            mapping[n_idx] = -1
    return mapping

def deleaf_tree(tree_obj):
    """
    Elimina todas las hojas (palabras) del árbol conservando las etiquetas.
    Confirmado en processed_data: el árbol objetivo en el source está deshojado.
    Ejemplo: (ПРД (СКЗ текст) (ЗП .)) → (ПРД (СКЗ ) (ЗП ))
    """
    def _helper(node):
        if isinstance(node, Tree):
            if len(node) == 1 and not isinstance(node[0], Tree):
                # Hoja: conservar etiqueta, eliminar palabra
                return f"({node.label()} )"
            else:
                children = [_helper(child) for child in node]
                return f"({node.label()} {' '.join(children)})"
        return ""
    return _helper(tree_obj)

def apply_mask_to_tree(tree_src, stanza_indices_to_mask, stanza_words):
    """
    Genera el árbol objetivo in-distribution:
    1. Deshojar el árbol completo (sin palabras)
    2. Reemplazar etiqueta del nodo padre con [MASK] para posiciones seleccionadas

    Confirmado en processed_data/random_mask_XX/test.source:
    - Árbol objetivo está deshojado: (ПРД (СКЗ ) (ЗП ))
    - Masking usa [MASK]: (ПРД ([MASK] (П-ПРД ) (СКЗ )) (ЗП ))
    """
    try:
        tree = Tree.fromstring(tree_src)
        leaf_positions = tree.treepositions('leaves')
        nltk_leaves = tree.leaves()
        nltk_to_st = map_leaves_to_stanza(stanza_words, nltk_leaves)

        # Marcar nodos padre a enmascarar
        for n_idx, leaf_pos in enumerate(leaf_positions):
            if nltk_to_st.get(n_idx, -1) in stanza_indices_to_mask:
                parent_pos = leaf_pos[:-1]
                if parent_pos:
                    tree[parent_pos].set_label(MASK_TOKEN)

        # Deshojar el árbol completo
        tree_tgt = deleaf_tree(tree)
        return tree_tgt

    except Exception:
        return tree_src

class io_bar_dummy:
    def update(self, n): pass
    def close(self): pass


# =====================================================================
# PASOS 1 Y 4: MAPAS DE ENMASCARAMIENTO
# =====================================================================

def paso1_enmascaramiento_plantilla(todas_las_lineas):
    print("\n[Paso 1] Calculando plantilla morfosintáctica con Stanza...")
    nlp = stanza.Pipeline(lang='ru', processors='tokenize,pos,lemma,depparse',
                          verbose=False, download_method=None)
    ratios, mapa = [], []
    for line in todas_las_lineas:
        doc = nlp(line)
        for sentence in doc.sentences:
            total = len(sentence.words)
            if total == 0:
                continue
            indices = []
            for idx, word in enumerate(sentence.words):
                feats = word.feats if word.feats else ""
                if (word.upos == 'NOUN' and 'Nom' in feats) or \
                   (word.upos == 'NOUN' and 'Ins' in feats) or \
                   (word.upos == 'NOUN' and 'Acc' in feats) or \
                   (word.upos == 'VERB' and word.lemma in {
                       "являться","сделаться","становиться","стать","оказываться",
                       "выступать","представлять","называть","называться","именовать",
                       "именоваться","объявляться","означать","понимать","пониматься",
                       "определять","определяться","считать","считаться","осмысливать",
                       "осмысливаться","трактовать","трактоваться","интерпретироваться",
                       "рассматривать","рассматриваться"
                   }) or \
                   (word.upos == 'PRON' and 'Dem' in feats) or \
                   (word.lemma in {'можно','следует','как'}):
                    indices.append(idx)
            ratios.append(len(indices) / total)
            mapa.append(indices)
    eta = sum(ratios) / len(ratios)
    print(f"✅ Paso 1 OK — η promedio: {eta*100:.2f}%")
    return ratios, mapa

def paso4_enmascaramiento_aleatorio(todas_las_lineas, mapa_plantilla, nlp_tok):
    print("\n[Paso 4] Generando mapa de ruido aleatorio...")
    mapa = []
    for idx, line in enumerate(todas_las_lineas):
        doc = nlp_tok(line)
        for sentence in doc.sentences:
            total = len(sentence.words)
            n = len(mapa_plantilla[idx])
            mapa.append(random.sample(range(total), min(n, total)))
    print("✅ Paso 4 OK — mapa aleatorio listo.")
    return mapa


# =====================================================================
# GENERACIÓN CON AESOP-RU (un solo checkpoint)
# =====================================================================

def generar_parafrasis(todas_las_lineas, mapa_indices, model_path, tag,
                       es_baseline=False, nlp_tok=None, debug=False):
    print(f"\n  [AESOP] Generando — {tag}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = RussianTreeParser()

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    tokenizer.src_lang = "ru_RU"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    model.eval()
    forced_id = tokenizer.lang_code_to_id["ru_RU"]

    resultados = []
    tmp_file = f"tmp_{tag}.txt"

    if debug:
        print(f"\n{'─'*50}")
        print(f"  DEBUG — primeras 3 paráfrasis ({tag})")
        print(f"{'─'*50}")

    for idx, oracion in enumerate(tqdm(todas_las_lineas, desc=tag, leave=False)):
        with open(tmp_file, "w", encoding="utf-8") as f:
            f.write(oracion + "\n")
        _, full_trees = parser.parse_file(tmp_file)
        tree_src = full_trees[0]

        if es_baseline:
            # baseline: árbol objetivo = árbol deshojado SIN máscaras
            # Confirmado en processed_data/full/test.source
            try:
                tree_obj = Tree.fromstring(tree_src)
                tree_tgt = deleaf_tree(tree_obj)
            except Exception:
                tree_tgt = tree_src
        else:
            doc = nlp_tok(oracion)
            stanza_words = [w.text for s in doc.sentences for w in s.words]
            tree_tgt = apply_mask_to_tree(
                tree_src,
                stanza_indices_to_mask=set(mapa_indices[idx]),
                stanza_words=stanza_words
            )

        prompt = f"{oracion}{SEP}{tree_src}{SEP}{tree_tgt}"
        inputs = tokenizer([prompt], return_tensors="pt",
                           truncation=True, max_length=640).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_id,
                max_length=256,
                num_beams=4,
                early_stopping=True,
                repetition_penalty=1.3
            )
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
        parafrasis = clean_paraphrase(decoded)
        resultados.append(parafrasis)

        if debug and idx < 3:
            print(f"  [{idx+1}] {oracion[:60]}")
            print(f"       → {parafrasis[:80]}")

    if debug:
        print(f"{'─'*50}\n")

    if os.path.exists(tmp_file):
        os.remove(tmp_file)
    del model, tokenizer
    torch.cuda.empty_cache()
    return resultados


# =====================================================================
# EVALUACIÓN DE CLASIFICADORES
# =====================================================================

def evaluar_clasificadores(textos, labels_true):
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    modelos = sorted([d for d in os.listdir(CLASSIFIERS_DIR)
                      if os.path.isdir(os.path.join(CLASSIFIERS_DIR, d))])
    resultados = {}
    for nombre in modelos:
        path = os.path.join(CLASSIFIERS_DIR, nombre)
        try:
            tok = AutoTokenizer.from_pretrained(path)
            tok.padding_side = "left" if nombre in DECODERS else "right"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForSequenceClassification.from_pretrained(path)
            model.config.pad_token_id = tok.pad_token_id
            model.to(device).eval()
            enc    = tok(textos, return_tensors="pt", padding=True,
                         truncation=True, max_length=512)
            ds     = TensorDataset(enc["input_ids"], enc["attention_mask"],
                                   torch.tensor(labels_true))
            loader = DataLoader(ds, batch_size=16, shuffle=False)
            preds, labs = [], []
            with torch.no_grad():
                for ids, att, lab in loader:
                    out = model(ids.to(device), attention_mask=att.to(device))
                    preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
                    labs.extend(lab.numpy())
            resultados[nombre] = f1_score(labs, preds, average="macro") * 100
        except Exception as e:
            print(f"      ❌ {nombre}: {e}")
        if 'model' in locals(): del model
        if 'tok'   in locals(): del tok
        torch.cuda.empty_cache()
        gc.collect()
    return resultados


# =====================================================================
# PIPELINE PRINCIPAL CON 3 SEEDS
# =====================================================================

def main():
    print("=" * 65)
    print("AUDITORÍA SINTÁCTICA AESOP-RU — PLANTILLA vs ALEATORIO (3 seeds)")
    print("=" * 65)

    lineas_g1 = cargar_lineas_limpias(G1_TEST_PATH)
    lineas_g2 = cargar_lineas_limpias(G2_TEST_PATH)
    todas     = lineas_g1 + lineas_g2
    labels    = [0] * len(lineas_g1) + [1] * len(lineas_g2)
    print(f"Dataset: {len(todas)} oraciones ({len(lineas_g1)} G1 / {len(lineas_g2)} G2)")

    _, mapa_plantilla = paso1_enmascaramiento_plantilla(todas)

    print("\n[Init] Cargando Stanza para tokenización...")
    nlp_tok = stanza.Pipeline(lang='ru', processors='tokenize',
                              verbose=False, download_method=None)
    print("✅ Stanza listo.")

    mapa_aleatorio = paso4_enmascaramiento_aleatorio(todas, mapa_plantilla, nlp_tok)

    # master[variante] = {
    #   "plantilla": {clasificador: [f1_s42, f1_s100, f1_s2026]},
    #   "aleatorio": {clasificador: [f1_s42, f1_s100, f1_s2026]},
    #   "bertscore_plantilla": [bs_s42, bs_s100, bs_s2026],
    # }
    master = {}

    for variante, checkpoints in AESOP_CHECKPOINTS.items():
        es_baseline = (variante == "baseline")
        print(f"\n{'='*55}\n🎯 VARIANTE: {variante.upper()}\n{'='*55}")

        acum_p = {}  # {clasificador: [f1_por_seed]}
        acum_a = {}
        bs_plantilla = []

        for seed_idx, ckpt_path in enumerate(checkpoints):
            seed_tag = ckpt_path.split("_seed_")[-1] if "_seed_" in ckpt_path else f"s{seed_idx}"

            if not os.path.exists(ckpt_path):
                print(f"  ⚠️ No encontrado: {ckpt_path} — omitiendo seed.")
                continue

            print(f"\n  ── Seed {seed_tag} ──")

            # Estrategia A: plantilla
            debug_este = (seed_idx == 0)  # solo debug en el primer seed
            par_p = generar_parafrasis(
                todas, mapa_plantilla, ckpt_path,
                f"{variante}_s{seed_tag}_P",
                es_baseline=es_baseline, nlp_tok=nlp_tok, debug=debug_este
            )
            bs = calcular_bertscore_promedio(par_p, todas)
            if bs is not None:
                bs_plantilla.append(bs)
                print(f"      BERTScore plantilla: {bs:.4f}")
            res_p = evaluar_clasificadores(par_p, labels)
            for cls, f1 in res_p.items():
                acum_p.setdefault(cls, []).append(f1)

            # Estrategia B: aleatorio
            par_a = generar_parafrasis(
                todas, mapa_aleatorio, ckpt_path,
                f"{variante}_s{seed_tag}_A",
                es_baseline=es_baseline, nlp_tok=nlp_tok, debug=False
            )
            res_a = evaluar_clasificadores(par_a, labels)
            for cls, f1 in res_a.items():
                acum_a.setdefault(cls, []).append(f1)

        master[variante] = {
            "plantilla": acum_p,
            "aleatorio": acum_a,
            "bertscore_plantilla": bs_plantilla,
        }

    # ── Reporte final ──────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("REPORTE FINAL — F1 PROMEDIO ± STD (3 seeds)")
    print("=" * 75)

    for variante, data in master.items():
        p_dict = data["plantilla"]
        a_dict = data["aleatorio"]
        bs_list = data["bertscore_plantilla"]

        bs_str = f"{np.mean(bs_list):.3f} ± {np.std(bs_list):.3f}" if bs_list else "N/A"
        print(f"\n── Variante: {variante.upper()} | BERTScore plantilla: {bs_str} ──")
        print(f"{'Clasificador':<20} | {'F1-P (μ±σ)':>14} | {'F1-A (μ±σ)':>14} | {'Δ(μP-μA)':>10}")
        print("-" * 65)

        todos_cls = sorted(set(p_dict) | set(a_dict))
        for cls in todos_cls:
            fp_vals = p_dict.get(cls, [])
            fa_vals = a_dict.get(cls, [])
            if not fp_vals or not fa_vals:
                continue
            fp_mu, fp_sd = np.mean(fp_vals), np.std(fp_vals)
            fa_mu, fa_sd = np.mean(fa_vals), np.std(fa_vals)
            delta = fp_mu - fa_mu
            print(f"{cls:<20} | {fp_mu:>6.2f}±{fp_sd:<5.2f} | {fa_mu:>6.2f}±{fa_sd:<5.2f} | {delta:>10.2f}")

    print("=" * 75)


if __name__ == "__main__":
    main()

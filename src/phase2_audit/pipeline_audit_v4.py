import os
import sys
import gc
import random
import torch
import stanza
import numpy as np
from tqdm import tqdm
from nltk.tree import Tree
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification

# --- CONFIGURACIÓN DE PATHS (Nivel: experimento_2_auditoria) ---
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ds_to_ps")))
sys.path.append(os.path.abspath(".."))
from helper.utils import russian_parsetree_extractor

# Rutas locales relativas a la carpeta actual
G1_TEST_PATH = "./data/test_clean_g1.txt"
G2_TEST_PATH = "./data/test_clean_g2.txt"
CLASSIFIERS_DIR = "./clasificadores_frozen"
AESOP_MODEL_PATH = "../results/bart-full_custom_mask_29_seed_42"  # Checkpoint óptimo para η=18.76%
AESOP_SEPARATOR = "##SEP##"

DECODERS = {"ruGPT3", "GPT-2", "OPT"}

# Fijar semillas para reproducibilidad
random.seed(42)
np.random.seed(42)

def cargar_lineas_limpias(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró el archivo en: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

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

def map_leaves_to_stanza_indices(stanza_words, nltk_leaves):
    """
    Mapea de forma robusta cada índice de nltk_leaves a su índice correspondiente 
    en stanza_words mediante el rastreo de ocurrencias y coincidencia de subcadenas.
    Resuelve el problema de desorden y discrepancia de guiones de los parsers rusos.
    """
    def clean(t):
        return ''.join(c for c in t.lower() if c.isalnum())
        
    stanza_clean = [clean(w) for w in stanza_words]
    nltk_clean = [clean(w) for w in nltk_leaves]
    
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
        # Estrategia 1: Coincidencia exacta de texto y número de ocurrencia
        for s_idx, (sw, socc) in enumerate(stanza_ref):
            if sw == w and socc == occ:
                mapping[n_idx] = s_idx
                found = True
                break
        
        # Estrategia 2: Fallback por subcadena (para manejar tokens unidos por guiones)
        if not found:
            for s_idx, (sw, socc) in enumerate(stanza_ref):
                if sw and (w in sw or sw in w):
                    mapping[n_idx] = s_idx
                    found = True
                    break
        if not found:
            mapping[n_idx] = -1
            
    return mapping

class io_bar_dummy:
    def update(self, n): pass
    def close(self): pass


# =====================================================================
# 🚀 PASO 1: ENMASCARAMIENTO POR PLANTILLA (SINTÁCTICO)
# =====================================================================
def paso1_enmascaramiento_plantilla(todas_las_lineas):
    print("\n[Fase 1] Aplicando filtros de Stanza y calculando ratios...")
    nlp = stanza.Pipeline(lang='ru', processors='tokenize,pos,lemma,depparse', verbose=False)
    
    ratios_calculados = []
    palabras_a_enmascarar_por_oracion = []
    
    for line in todas_las_lineas:
        doc = nlp(line)
        for sentence in doc.sentences:
            total_words = len(sentence.words)
            if total_words == 0:
                continue
                
            indices_mascaras = []
            for idx, word in enumerate(sentence.words):
                feats = word.feats if word.feats else ""
                
                if (word.upos == 'NOUN' and 'Nom' in feats) or \
                   (word.upos == 'NOUN' and 'Ins' in feats) or \
                   (word.upos == 'NOUN' and 'Acc' in feats) or \
                   (word.upos == 'VERB' and word.lemma in {
                       "являться", "сделаться", "становиться", "стать", "оказываться", 
                       "выступать", "представлять", "называть", "называться", "именовать", 
                       "именоваться", "объявляться", "означать", "понимать", "пониматься", 
                       "определять", "определяться", "считать", "считаться", "осмысливать", 
                       "осмысливаться", "трактовать", "трактоваться", "интерпретироваться", 
                       "рассматривать", "рассматриваться"
                   }) or \
                   (word.upos == 'PRON' and 'Dem' in feats) or \
                   (word.lemma in {'можно', 'следует', 'как'}):
                    indices_mascaras.append(idx)
            
            ratio = len(indices_mascaras) / total_words
            ratios_calculados.append(ratio)
            palabras_a_enmascarar_por_oracion.append(indices_mascaras)
            
    ratio_promedio = sum(ratios_calculados) / len(ratios_calculados)
    print(f"✅ Paso 1 Completado. Ratio promedio global (η): {ratio_promedio * 100:.2f}%")
    return ratios_calculados, palabras_a_enmascarar_por_oracion


# =====================================================================
# 🤖 PASOS 2 y 4b: GENERACIÓN EN ESTRUCTURA DE NODOS (IN-DISTRIBUTION)
# =====================================================================
def pasos_generacion_aesop(todas_las_lineas, mapa_enmascaramiento, descripcion_fase):
    print(f"\n[AESOP] Generando paráfrasis controladas para: {descripcion_fase}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    nlp_tokenize = stanza.Pipeline(lang='ru', processors='tokenize', verbose=False)
    parser = russian_parsetree_extractor()
    tokenizer = AutoTokenizer.from_pretrained(AESOP_MODEL_PATH, use_fast=False)
    tokenizer.src_lang = "ru_RU"
    model = AutoModelForSeq2SeqLM.from_pretrained(AESOP_MODEL_PATH).to(device)
    model.eval()
    forced_id = tokenizer.lang_code_to_id["ru_RU"]
    
    resultados_parafrasis = []
    tmp_file = "tmp_pipeline_tree.txt"
    
    for idx, oracion in enumerate(tqdm(todas_las_lineas, desc="AESOP Generation")):
        with open(tmp_file, "w", encoding="utf-8") as t_f:
            t_f.write(oracion + "\n")
            
        # Extraer árbol completo original
        _, full_trees = parser.run(tmp_file, progress_bar=io_bar_dummy())
        tree_src = wrap_in_distribution(full_trees[0])
        
        try:
            tree = Tree.fromstring(tree_src)
            leaf_positions = tree.treepositions('leaves')
            nltk_leaves = tree.leaves()
            
            # Obtener tokens de Stanza correspondientes
            doc = nlp_tokenize(oracion)
            stanza_words = [w.text for s in doc.sentences for w in s.words]
            
            # Mapeo léxico robusto para neutralizar el desorden del parser
            nltk_to_stanza_map = map_leaves_to_stanza_indices(stanza_words, nltk_leaves)
            indices_a_modificar_stanza = mapa_enmascaramiento[idx]
            
            # Proyectar la máscara sobre el nodo pre-terminal (padre) emulando train_custom_mask.py
            for nltk_idx, leaf_pos in enumerate(leaf_positions):
                corresponding_stanza_idx = nltk_to_stanza_map.get(nltk_idx, -1)
                if corresponding_stanza_idx in indices_a_modificar_stanza:
                    parent_pos = leaf_pos[:-1]
                    if parent_pos:
                        tree[parent_pos].set_label("<mask_tree>")
            
            # Linearizar el árbol preservando las palabras pero con las etiquetas de nodos enmascaradas
            tree_tgt = " ".join(tree.pformat(margin=100000).split())
        except Exception as e:
            tree_tgt = tree_src
        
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
        resultados_parafrasis.append(parrafo_limpio)
        
    if os.path.exists(tmp_file):
        os.remove(tmp_file)
        
    del model
    del tokenizer
    torch.cuda.empty_cache()
    
    return resultados_parafrasis


# =====================================================================
# 🧪 PASOS 3 y 5: EVALUACIÓN DIRECTA DE CLASIFICADORES (EN LOTES)
# =====================================================================
def pasos_evaluar_clasificadores(textos_evaluacion, labels_true, fase_nombre):
    print(f"\n[Clasificadores] Evaluando rendimiento (Macro-F1) para: {fase_nombre}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    modelos_disponibles = [d for d in os.listdir(CLASSIFIERS_DIR) if os.path.isdir(os.path.join(CLASSIFIERS_DIR, d))]
    resultados_f1 = {}
    
    for model_name in modelos_disponibles:
        model_path = os.path.join(CLASSIFIERS_DIR, model_name)
        print(f"   ➔ Cargando clasificador congelado: {model_name}...")
        
        try:
            tok = AutoTokenizer.from_pretrained(model_path)
            is_decoder = model_name in DECODERS
            
            tok.padding_side = "left" if is_decoder else "right"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
                
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
            model.config.pad_token_id = tok.pad_token_id
            model.to(device)
            model.eval()
            
            enc = tok(textos_evaluacion, return_tensors="pt", padding=True, truncation=True, max_length=512)
            
            ds_audit = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels_true))
            loader = DataLoader(ds_audit, batch_size=16, shuffle=False)
            
            preds, labs = [], []
            with torch.no_grad():
                for ids, att, lab in loader:
                    out = model(ids.to(device), attention_mask=att.to(device))
                    preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
                    labs.extend(lab.numpy())
            
            f1 = f1_score(labs, preds, average="macro")
            resultados_f1[model_name] = f1 * 100
            print(f"      🎯 [Resultado] Macro-F1: {f1*100:.2f}%")
            
        except Exception as e:
            print(f"      ❌ Error al evaluar el modelo {model_name}: {e}")
            
        if 'model' in locals(): del model
        if 'tok' in locals(): del tok
        torch.cuda.empty_cache()
        gc.collect()
        
    return resultados_f1


# =====================================================================
# 🎲 PASO 4: ENMASCARAMIENTO ALEATORIO
# =====================================================================
def paso4_enmascaramiento_aleatorio(todas_las_lineas, mapa_plantilla):
    print("\n[Fase 4] Aplicando ruido aleatorio conservando proporciones...")
    nlp = stanza.Pipeline(lang='ru', processors='tokenize', verbose=False)
    
    mapa_aleatorio = []
    for idx, line in enumerate(todas_las_lineas):
        doc = nlp(line)
        for sentence in doc.sentences:
            total_words = len(sentence.words)
            num_a_enmascarar = len(mapa_plantilla[idx])
            
            indices_aleatorios = random.sample(range(total_words), min(num_a_enmascarar, total_words))
            mapa_aleatorio.append(indices_aleatorios)
            
    print("Base de datos de control aleatorio lista.")
    return mapa_aleatorio


# =====================================================================
# 🏁 PIPELINE PRINCIPAL
# =====================================================================
def main():
    print("=========================================================")
    print("=== INICIANDO EXPERIMENTO COMPLETO DE AUDITORÍA SINTÁCTICA ===")
    print("=========================================================")
    
    lineas_g1 = cargar_lineas_limpias(G1_TEST_PATH)
    lineas_g2 = cargar_lineas_limpias(G2_TEST_PATH)
    todas_las_lineas = lineas_g1 + lineas_g2
    
    labels_true = [0] * len(lineas_g1) + [1] * len(lineas_g2)
    print(f"📊 Dataset cargado: {len(todas_las_lineas)} oraciones ({len(lineas_g1)} G1 / {len(lineas_g2)} G2).")
    
    # --- ESTRATEGIA A: PLANTILLAS SINTÁCTICAS (Pasos 1, 2 y 3) ---
    ratios, mapa_plantilla = paso1_enmascaramiento_plantilla(todas_las_lineas)
    parafrasis_plantilla = pasos_generacion_aesop(todas_las_lineas, mapa_plantilla, "Plantillas Sintácticas")
    res_plantilla = pasos_evaluar_clasificadores(parafrasis_plantilla, labels_true, "Data Perturbada por Plantilla")
    
    # --- ESTRATEGIA B: RUIDO ALEATORIO (Pasos 4 y 5) ---
    mapa_aleatorio = paso4_enmascaramiento_aleatorio(todas_las_lineas, mapa_plantilla)
    parafrasis_aleatorias = pasos_generacion_aesop(todas_las_lineas, mapa_aleatorio, "Ruido Aleatorio")
    res_aleatorio = pasos_evaluar_clasificadores(parafrasis_aleatorias, labels_true, "Data Perturbada Aleatoriamente")
    
    # --- 📊 PASO 6: TABLA COMPARATIVA DE RESULTADOS ---
    print("\n" + "="*65)
    print("=== 📊 PASO 6: DIAGNÓSTICO FINAL Y COMPARACIÓN DE CALIDAD ===")
    print("="*65)
    print(f"{'Arquitectura Modelo':<20} | {'F1 Plantilla (%)':<16} | {'F1 Aleatorio (%)':<16} | {'Delta (P - A)':<12}")
    print("-" * 65)
    
    todos_los_modelos = set(res_plantilla.keys()).union(set(res_aleatorio.keys()))
    for model in sorted(todos_los_modelos):
        f1_p = res_plantilla.get(model, 0.0)
        f1_a = res_aleatorio.get(model, 0.0)
        delta = f1_p - f1_a
        print(f"{model:<20} | {f1_p:<16.2f} | {f1_a:<16.2f} | {delta:<12.2f}")
    print("="*65)


if __name__ == "__main__":
    main()

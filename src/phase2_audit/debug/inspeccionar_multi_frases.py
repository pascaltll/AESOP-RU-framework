import os
import sys
import torch
import re
import stanza
from nltk.tree import Tree

# Configuración de herencia MFTI
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from helper.utils import russian_parsetree_extractor
from pipeline_audit_v4 import map_leaves_to_stanza_indices

AESOP_SEPARATOR = "##SEP##"
G1_TEST_PATH = "./data/test_clean_g1.txt"

# 🎯 EVALUAREMOS LA FAMILIA COMPLETA DE TU TESIS
ALL_CHECKPOINTS = {
    "baseline_00": "../results/bart-full_baseline_00_seed_42",
    "mask_03":     "../results/bart-full_custom_mask_03_seed_42",
    "mask_05":     "../results/bart-full_custom_mask_05_seed_42",
    "mask_09":     "../results/bart-full_custom_mask_09_seed_42",
    "mask_29":     "../results/bart-full_custom_mask_29_seed_42"
}

def wrap_in_distribution(tree_str):
    tree_str = tree_str.strip()
    return f"(ПРД {tree_str} (ЗП .))" if tree_str.startswith("(ОСН") else tree_str

def limpiar_basura_sintactica(texto):
    if not texto.strip(): return ""
    texto = texto.replace('ru_RU', ' ').replace('en_XX', ' ')
    texto = re.sub(r'\b[a-z]{2}_[A-Z]{2}\b', ' ', texto)
    texto = re.sub(r'\([А-ЯЁA-Z\s\-]+', ' ', texto)
    texto = texto.replace('(', ' ').replace(')', ' ')
    texto = re.sub(r'\b[А-ЯЁA-Z]+\b', ' ', texto)
    texto = re.sub(r'\s-\s', ' ', texto)
    texto = re.sub(r'-+', '-', texto)
    return re.sub(r'\s+', ' ', texto).strip()

def clean_nltk_deleaf(tree_obj):
    def _helper(node):
        if isinstance(node, Tree):
            if len(node) == 1 and not isinstance(node[0], Tree):
                return f"({node.label()})"
            else:
                children_strs = [_helper(child) for child in node]
                return f"({node.label()} {' '.join(children_strs)})"
        return ""
    return _helper(tree_obj)

def aplicar_filtro_morfosintactico(oracion, nlp):
    """Aplica la plantilla sintáctica de Stanza para extraer los índices a enmascarar"""
    doc = nlp(oracion)
    indices_mascaras = []
    for sentence in doc.sentences:
        for idx, word in enumerate(sentence.words):
            feats = word.feats if word.feats else ""
            if (word.upos == 'NOUN' and 'Nom' in feats) or \
               (word.upos == 'NOUN' and 'Ins' in feats) or \
               (word.upos == 'NOUN' and 'Acc' in feats) or \
               (word.upos == 'VERB' and word.lemma in {"являться", "становиться", "стать"}) or \
               (word.upos == 'PRON' and 'Dem' in feats):
                indices_mascaras.append(idx)
    return indices_mascaras

def main():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=========================================================")
    print("🔬 AUDITORÍA VISUAL MULTI-FRASE Y MULTI-MODELO (AESOP_RU)")
    print("=========================================================")
    
    # 1. Cargar las primeras 3 oraciones del dataset real
    if not os.path.exists(G1_TEST_PATH):
        print(f"❌ Error: No se encuentra el archivo {G1_TEST_PATH}")
        return
        
    with open(G1_TEST_PATH, "r", encoding="utf-8") as f:
        oraciones_test = [line.strip() for line in f if line.strip()][:3]
        
    # Inicializar el parser sintáctico y Stanza
    parser_arboles = russian_parsetree_extractor()
    nlp_stanza = stanza.Pipeline(lang='ru', processors='tokenize,pos,lemma,depparse', verbose=False)
    
    for f_idx, oracion in enumerate(oraciones_test, 1):
        print(f"\n🧩 Oración #{f_idx}: \"{oracion}\"")
        print("-" * 65)
        
        # Extraer el árbol original
        tmp_f = f"tmp_multi_{f_idx}.txt"
        with open(tmp_f, "w", encoding="utf-8") as f: f.write(oracion + "\n")
        _, full_trees = parser_arboles.run(tmp_f, progress_bar=None)
        if os.path.exists(tmp_f): os.remove(tmp_f)
        
        tree_src = wrap_in_distribution(full_trees[0])
        indices_a_enmascarar = aplicar_filtro_morfosintactico(oracion, nlp_stanza)
        
        # Tokenizar para alineación léxica
        doc_tokens = nlp_stanza(oracion)
        stanza_words = [w.text for s in doc_tokens.sentences for w in s.words]
        
        # Iterar el lote por cada modelo funcional de tu almacenamiento
        for name, path in ALL_CHECKPOINTS.items():
            if not os.path.exists(path): continue
            
            # Reconstruir el target sintáctico
            if name == "baseline_00":
                tree_tgt = tree_src
            else:
                try:
                    tree = Tree.fromstring(tree_src)
                    leaf_positions = tree.treepositions('leaves')
                    nltk_leaves = tree.leaves()
                    
                    nltk_to_stanza_map = map_leaves_to_stanza_indices(stanza_words, nltk_leaves)
                    
                    for nltk_idx, leaf_pos in enumerate(leaf_positions):
                        corresponding_stanza_idx = nltk_to_stanza_map.get(nltk_idx, -1)
                        if corresponding_stanza_idx in indices_a_enmascarar:
                            parent_pos = leaf_pos[:-1]
                            if parent_pos:
                                tree[parent_pos].set_label("<mask>") # Token nativo de tu tesis
                    
                    tree_tgt = clean_nltk_deleaf(tree)
                except:
                    tree_tgt = tree_src
            
            # Inferencia con Forced ID
            tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
            tokenizer.src_lang = "ru_RU"
            forced_id = tokenizer.lang_code_to_id["ru_RU"]
            
            model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
            model.eval()
            
            prompt = f"{oracion}{AESOP_SEPARATOR}{tree_src}{AESOP_SEPARATOR}{tree_tgt}"
            inputs = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=640).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_id,
                    max_length=256,
                    num_beams=4,
                    no_repeat_ngram_size=4,
                    early_stopping=True
                )
                
            decoded_raw = tokenizer.decode(outputs[0], skip_special_tokens=False)
            
            paraphrase = decoded_raw
            if AESOP_SEPARATOR in decoded_raw:
                paraphrase = decoded_raw.rsplit(AESOP_SEPARATOR, 1)[1]
            paraphrase = paraphrase.replace("</s>", "").strip()
            texto_limpio = limpiar_basura_sintactica(paraphrase)
            
            print(f"   📊 [{name.upper():<11}] ➔ Salida Sanitizada: \"{texto_limpio}\"")
            
            del model, tokenizer
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

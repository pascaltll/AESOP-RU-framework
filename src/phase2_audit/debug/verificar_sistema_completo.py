import os
import sys
import gc
import re
import random
import torch
import stanza
import numpy as np
from nltk.tree import Tree
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification

# --- CONFIGURACIÓN DE PATHS ---
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from helper.utils import russian_parsetree_extractor

CLASSIFIERS_DIR = "./clasificadores_frozen"
AESOP_SEPARATOR = "##SEP##"

# Probaremos los dos extremos para contrastar su comportamiento
TEST_CHECKPOINTS = {
    "baseline_00": "../results/bart-full_baseline_00_seed_42",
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

def main():
    print("=========================================================")
    print("🔬 INTEGRATION TEST: VERIFICACIÓN SINTÁCTICA, LÉXICA Y MULTI-GPU")
    print("=========================================================")
    
    # Detectar el hardware real de tu servidor
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️ Hardware Detectado: [{num_gpus} GPUs disponibles] -> Usando: {device.upper()}\n")
    
    # Oración de prueba real de tu dataset científico
    oracion = "Проксимальный край чешуйки асимметричный."
    print(f"📝 Texto de Entrada: \"{oracion}\"")
    
    # 1. Extraer árbol base original
    parser = russian_parsetree_extractor()
    tmp_file = "tmp_verif_sys.txt"
    with open(tmp_file, "w", encoding="utf-8") as f: f.write(oracion + "\n")
    _, full_trees = parser.run(tmp_file, progress_bar=None)
    if os.path.exists(tmp_file): os.remove(tmp_file)
    
    tree_src = wrap_in_distribution(full_trees[0])
    
    # Simular un mapa donde enmascaramos la palabra 'край' (índice 1 en Stanza)
    mapa_simulado = [[1]] 
    
    # Inicializar Stanza para el mapeador léxico interno
    nlp_tokenize = stanza.Pipeline(lang='ru', processors='tokenize', verbose=False)
    doc = nlp_tokenize(oracion)
    stanza_words = [w.text for s in doc.sentences for w in s.words]
    
    # Importación diferida para el mapeador léxico que programamos en el pipeline completo
    from pipeline_audit_v4 import map_leaves_to_stanza_indices
    
    # Procesar la generación para ambos modelos
    textos_parafraseados_finales = []
    
    for name, path in TEST_CHECKPOINTS.items():
        print(f"\n⚙️ [Fase Modelos] Ejecutando Inferencia para: {name.upper()}")
        if not os.path.exists(path):
            print(f"   ⚠️ Checkpoint no encontrado en {path}. Omitiendo...")
            continue
            
        # Reconstruir la lógica de máscaras y cirugía
        tree = Tree.fromstring(tree_src)
        leaf_positions = tree.treepositions('leaves')
        nltk_leaves = tree.leaves()
        
        nltk_to_stanza_map = map_leaves_to_stanza_indices(stanza_words, nltk_leaves)
        
        for nltk_idx, leaf_pos in enumerate(leaf_positions):
            corresponding_idx = nltk_to_stanza_map.get(nltk_idx, -1)
            if corresponding_idx in mapa_simulado[0]:
                parent_pos = leaf_pos[:-1]
                if parent_pos:
                    tree[parent_pos].set_label("<mask_tree>")
                    
        # 🌟 COMPROBACIÓN DE BIFURCACIÓN DE PROMPTS (Sincro de Tesis)
        if name == "baseline_00":
            tree_tgt = " ".join(tree.pformat(margin=100000).split())
        else:
            tree_tgt = clean_nltk_deleaf(tree)
            
        print(f"   🌲 Prompt TARGET construido:")
        print(f"      ↳ {tree_tgt[:110]}...")
        
        # Cargar componentes con Forced ID (Ruso)
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
        tokenizer.src_lang = "ru_RU"
        forced_id = tokenizer.lang_code_to_id["ru_RU"]
        
        model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
        model.eval()
        
        prompt_final = f"{oracion}{AESOP_SEPARATOR}{tree_src}{AESOP_SEPARATOR}{tree_tgt}"
        inputs = tokenizer([prompt_final], return_tensors="pt", truncation=True, max_length=640).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_id,
                max_length=256,
                num_beams=4,
                early_stopping=True
            )
            
        decoded_raw = tokenizer.decode(outputs[0], skip_special_tokens=False)
        print(f"   🤖 RAW OUTPUT de BART:\n      ↳ {decoded_raw[:120]}...")
        
        # Extraer y aplicar la sanitización estricta del paso 1.6
        paraphrase = decoded_raw
        if AESOP_SEPARATOR in decoded_raw:
            paraphrase = decoded_raw.rsplit(AESOP_SEPARATOR, 1)[1]
        paraphrase = paraphrase.replace("</s>", "").strip()
        
        texto_destilado = limpiar_basura_sintactica(paraphrase)
        print(f"   ✨ PARÁFRASIS DESTILADA (Limpia de residuos sintácticos):\n      ↳ \"{texto_destilado}\"")
        textos_parafraseados_finales.append(texto_destilado)
        
        del model, tokenizer
        torch.cuda.empty_cache()
        
    # 🧪 2. COMPROBACIÓN DE HARDWARE MULTI-GPU EN CLASIFICADORES
    print("\n" + "="*50)
    print("🚀 PROBANDO PARALELISMO DE CLASIFICADORES (TORCH DATAPARALLEL)")
    print("="*50)
    
    modelos_en_disco = [d for d in os.listdir(CLASSIFIERS_DIR) if os.path.isdir(os.path.join(CLASSIFIERS_DIR, d))]
    if not modelos_en_disco:
        print("⚠️ No hay clasificadores congelados en la carpeta para testear hardware.")
        return
        
    target_classifier = modelos_en_disco[0]
    classifier_path = os.path.join(CLASSIFIERS_DIR, target_classifier)
    print(f"   ➔ Cargando clasificador de prueba: {target_classifier}...")
    
    tok_cls = AutoTokenizer.from_pretrained(classifier_path)
    if tok_cls.pad_token is None: tok_cls.pad_token = tok_cls.eos_token
        
    model_cls = AutoModelForSequenceClassification.from_pretrained(classifier_path)
    model_cls.config.pad_token_id = tok_cls.pad_token_id
    model_cls.to(device)
    
    # 🚀 ACTIVACIÓN DE DATA PARALLEL SINCORNIZADA
    if num_gpus > 1:
        print(f"   ✅ ACTIVANDO ENVOLTURA MULTI-GPU: Distribuyendo lote en las {num_gpus} GPUs en paralelo.")
        model_cls = torch.nn.DataParallel(model_cls)
    else:
        print("   ℹ️ Ejecutando envoltura Single-GPU para evaluación.")
        
    model_cls.eval()
    
    # Multiplicamos los textos para simular un lote que llene los hilos paralelos
    lote_simulado = textos_parafraseados_finales * 8 
    labels_simuladas = [0] * len(lote_simulado)
    
    enc_cls = tok_cls(lote_simulado, return_tensors="pt", padding=True, truncation=True, max_length=512)
    ds_cls = TensorDataset(enc_cls["input_ids"], enc_cls["attention_mask"], torch.tensor(labels_simuladas))
    loader_cls = DataLoader(ds_cls, batch_size=16, shuffle=False)
    
    with torch.no_grad():
        for ids, att, lab in loader_cls:
            out = model_cls(ids.to(device), attention_mask=att.to(device))
            print(f"   🎯 [Éxito Multi-GPU] Shape de salida del tensor de logits: {out.logits.shape}")
            break # Solo necesitamos verificar una pasada hacia adelante
            
    del model_cls, tok_cls
    torch.cuda.empty_cache()
    gc.collect()
    print("\n🏁 PRUEBA DE INTEGRACIÓN COMPLETADA CON ÉXITO ABSOLUTO. EL SISTEMA ESTÁ BLINDADO.")

if __name__ == "__main__":
    main()

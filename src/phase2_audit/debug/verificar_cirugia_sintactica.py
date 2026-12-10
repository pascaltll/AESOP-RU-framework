import os
import sys
import stanza
from nltk.tree import Tree

# --- CONFIGURACIÓN DE PATHS ---
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from helper.utils import russian_parsetree_extractor

G1_TEST_PATH = "./data/test_clean_g1.txt"

def clean(t):
    return ''.join(c for c in t.lower() if c.isalnum())

def map_leaves_to_stanza_indices(stanza_words, nltk_leaves):
    """Mapea de forma robusta hojas de NLTK a índices de Stanza por coincidencia léxica"""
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

def clean_nltk_deleaf(tree_obj):
    """Elimina todas las palabras (hojas) del árbol dejando el esqueleto abstracto"""
    def _helper(node):
        if isinstance(node, Tree):
            if len(node) == 1 and not isinstance(node[0], Tree):
                return f"({node.label()})"
            else:
                children_strs = [_helper(child) for child in node]
                return f"({node.label()} {' '.join(children_strs)})"
        return ""
    return _helper(tree_obj)

class io_bar_dummy:
    def update(self, n): pass
    def close(self): pass

def main():
    print("=========================================================")
    print("🔬 PRUEBA UNITARIA: CIRUGÍA SINTÁCTICA Y ALINEACIÓN")
    print("=========================================================")
    
    # 1. Cargar la primera oración real del dataset
    with open(G1_TEST_PATH, "r", encoding="utf-8") as f:
        oraciones = [line.strip() for line in f if line.strip()]
    oracion = oraciones[1]  # Usamos la oración índice 1 ("Проксимальный край...")
    
    print(f"📝 Oración Original de Test:\n   \"{oracion}\"")
    
    # 2. Procesamiento Léxico-Morfológico con Stanza
    print("\n[Paso 1] Ejecutando Stanza para buscar objetivos de la plantilla...")
    nlp = stanza.Pipeline(lang='ru', processors='tokenize,pos,lemma,depparse', verbose=False)
    doc = nlp(oracion)
    
    stanza_words = []
    indices_a_enmascarar_stanza = []
    
    for sentence in doc.sentences:
        for idx, word in enumerate(sentence.words):
            stanza_words.append(word.text)
            feats = word.feats if word.feats else ""
            # Simular la plantilla del asesor: Sustantivo en caso Nominativo o Genitivo, etc.
            if word.upos == 'NOUN' and ('Nom' in feats or 'Gen' in feats):
                indices_a_enmascarar_stanza.append(idx)
                
    print(f"   📊 Tokens Stanza ({len(stanza_words)}): {stanza_words}")
    print(f"   🎯 Índices identificados por la plantilla: {indices_a_enmascarar_stanza}")
    for i in indices_a_enmascarar_stanza:
        print(f"      ↳ Palabra objetivo: '{stanza_words[i]}'")
        
    # 3. Procesamiento Estructural con el Extractor Sintáctico de Brandeis
    print("\n[Paso 2] Extrayendo árbol de constituyentes (NLTK)...")
    parser = russian_parsetree_extractor()
    tmp_file = "tmp_test_surgical.txt"
    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(oracion + "\n")
    _, full_trees = parser.run(tmp_file, progress_bar=io_bar_dummy())
    if os.path.exists(tmp_file): os.remove(tmp_file)
    
    tree = Tree.fromstring(full_trees[0])
    nltk_leaves = tree.leaves()
    leaf_positions = tree.treepositions('leaves')
    
    print(f"   🌲 Hojas NLTK de Constituyentes ({len(nltk_leaves)}): {nltk_leaves}")
    
    # 4. ALINEACIÓN CRÍTICA (String-Matching)
    print("\n[Paso 3] Ejecutando motor de alineación léxica robusta...")
    nltk_to_stanza_map = map_leaves_to_stanza_indices(stanza_words, nltk_leaves)
    
    print("   📋 Resultado del emparejamiento:")
    for nltk_idx, leaf_text in enumerate(nltk_leaves):
        corresponding_stanza_idx = nltk_to_stanza_map.get(nltk_idx, -1)
        print(f"      ↳ Hoja NLTK [{nltk_idx}] '{leaf_text}' ➔ Mapea a Stanza ID: {corresponding_stanza_idx}")

    # 5. CIRUGÍA DEL ÁRBOL A NIVEL DE NODOS PRE-TERMINALES
    print("\n[Paso 4] Aplicando enmascaramiento quirúrgico en nodos jerárquicos...")
    for nltk_idx, leaf_pos in enumerate(leaf_positions):
        corresponding_stanza_idx = nltk_to_stanza_map.get(nltk_idx, -1)
        if corresponding_stanza_idx in indices_a_enmascarar_stanza:
            parent_pos = leaf_pos[:-1] # Subir al nodo padre (Pre-terminal)
            if parent_pos:
                old_label = tree[parent_pos].label()
                tree[parent_pos].set_label("<mask_tree>")
                print(f"      ✅ Nodo enmascarado con éxito: Etiqueta '{old_label}' cambiada a '<mask_tree>' para la palabra '{nltk_leaves[nltk_idx]}'")
                
    # 6. DESHOJADO DEL ÁRBOL OBJETIVO (In-Distribution)
    print("\n[Paso 5] Aplicando clean_nltk_deleaf() para generar el esqueleto abstracto...")
    tree_tgt_abstracto = clean_nltk_deleaf(tree)
    
    print("\n=========================================================")
    print("🏆 RESULTADO DEL PROMPT FINAL PARA EL ENCODER DE AESOP")
    print("=========================================================")
    print(f"1. ORACIÓN FUENTE:\n   {oracion}\n")
    print(f"2. ÁRBOL FUENTE COMPLETO (Con palabras):\n   {full_trees[0]}\n")
    print(f"3. ÁRBOL TARGET MODIFICADO ABSTRACTO (In-Distribution):\n   {tree_tgt_abstracto}")
    print("=========================================================")

if __name__ == "__main__":
    main()

import os
import sys
import stanza
from nltk.tree import Tree

# Configuración de paths para cargar el extractor
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from helper.utils import russian_parsetree_extractor

G1_TEST_PATH = "./data/test_clean_g1.txt"
G2_TEST_PATH = "./data/test_clean_g2.txt"

class io_bar_dummy:
    def update(self, n): pass
    def close(self): pass

def main():
    print("=========================================================")
    print("🔍 DETECTOR DE DESALINEACIÓN SILENCIOSA (STANZA vs NLTK)")
    print("=========================================================")
    
    # Cargar oraciones reales
    with open(G1_TEST_PATH, "r", encoding="utf-8") as f:
        lineas = [l.strip() for l in f if l.strip()]
    with open(G2_TEST_PATH, "r", encoding="utf-8") as f:
        lineas += [l.strip() for l in f if l.strip()]
        
    print(f"📊 Analizando {len(lineas)} oraciones del dataset...")
    
    # Inicializar herramientas
    nlp = stanza.Pipeline(lang='ru', processors='tokenize', verbose=False)
    parser = russian_parsetree_extractor()
    tmp_file = "tmp_verif.txt"
    
    desalineadas = 0
    total_analizado = 0
    
    for idx, oracion in enumerate(lineas):
        total_analizado += 1
        
        # 1. Obtener tokens de Stanza
        doc = nlp(oracion)
        stanza_words = [w.text for s in doc.sentences for w in s.words]
        
        # 2. Obtener hojas de NLTK
        with open(tmp_file, "w", encoding="utf-8") as t_f:
            t_f.write(oracion + "\n")
        _, full_trees = parser.run(tmp_file, progress_bar=io_bar_dummy())
        
        try:
            tree = Tree.fromstring(full_trees[0])
            nltk_leaves = tree.leaves()
        except:
            print(f"   ❌ Error al parsear árbol en oración {idx}")
            continue
            
        # 3. Verificar coincidencia exacta
        if stanza_words != nltk_leaves:
            desalineadas += 1
            if desalineadas <= 3:  # Mostrar solo los primeros 3 errores como ejemplo
                print(f"\n⚠️ ORACIÓN DESALINEADA DETECTADA (Índice {idx}):")
                print(f"   Texto: \"{oracion[:70]}...\"")
                print(f"   Stanza ({len(stanza_words)} tokens): {stanza_words}")
                print(f"   NLTK   ({len(nltk_leaves)} hojas):  {nltk_leaves}")
                print(f"   Diferencia en longitud: {len(stanza_words) - len(nltk_leaves)}")
                print("-" * 50)

    if os.path.exists(tmp_file):
        os.remove(tmp_file)
        
    porcentaje_error = (desalineadas / total_analizado) * 100
    print("\n=========================================================")
    print("📊 RESULTADO DEL DIAGNÓSTICO FINAL")
    print("=========================================================")
    print(f"Oraciones procesadas: {total_analizado}")
    print(f"Oraciones con desalineación: {desalineadas}")
    print(f"Porcentaje de peligro estructural: {porcentaje_error:.2f}%")
    
    if desalineadas > 0:
        print("🚨 ALERTA: El experimento contiene un bug de desalineación indexical.")
    else:
        print("✅ TODO EN ORDEN: Los espacios de índices coinciden perfectamente.")
    print("=========================================================")

if __name__ == "__main__":
    main()

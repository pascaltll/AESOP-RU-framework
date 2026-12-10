import os
import sys
import torch
import re
from nltk.tree import Tree

sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from helper.utils import russian_parsetree_extractor

AESOP_SEPARATOR = "##SEP##"
CHECKPOINTS_VIABLES = {
    "baseline_00": "../results/bart-full_baseline_00_seed_42",
    "mask_03":     "../results/bart-full_custom_mask_03_seed_42",
    "mask_05":     "../results/bart-full_custom_mask_05_seed_42",
    "mask_09":     "../results/bart-full_custom_mask_09_seed_42"
}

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
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    oracion = "Проксимальный край чешуйки асимметричный."
    print(f"📝 ORACIÓN FUENTE: {oracion}\n")
    
    parser = russian_parsetree_extractor()
    tmp_file = "tmp_inspeccion.txt"
    with open(tmp_file, "w", encoding="utf-8") as f: f.write(oracion + "\n")
    _, full_trees = parser.run(tmp_file, progress_bar=None)
    if os.path.exists(tmp_file): os.remove(tmp_file)
    tree_src = full_trees[0].strip()
    
    # Simular una máscara en la etiqueta del token 'край'
    try:
        tree = Tree.fromstring(tree_src)
        # Forzar la sustitución por el token nativo <mask_tree> o <mask_tree> según tu cirugía
        # En tu paso 2.1 usabas "<mask>"
        tree[0][1][1][0].set_label("<mask>") 
        tree_tgt_abstracto = clean_nltk_deleaf(tree)
    except:
        tree_tgt_abstracto = tree_src

    for name, path in CHECKPOINTS_VIABLES.items():
        if not os.path.exists(path): continue
        
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
        tokenizer.src_lang = "ru_RU"
        forced_id = tokenizer.lang_code_to_id["ru_RU"]
        
        model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
        model.eval()
        
        # Sincronización de targets según tu regla del paso 1.5
        tree_tgt = tree_src if name == "baseline_00" else tree_tgt_abstracto
        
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
        
        print(f"📊 [{name.upper()}] ➔ Salida Sanitizada: \"{texto_limpio}\"")
        
        del model, tokenizer
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

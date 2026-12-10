import os
import sys
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Configuración de rutas nativas de tu tesis
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ds_to_ps")))
sys.path.append(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from helper.utils import russian_parsetree_extractor, deleaf

AESOP_MODEL_PATH = "../results/bart-full_baseline_00_seed_42"
AESOP_SEPARATOR = "##SEP##"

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

def main():
    print("=========================================================")
    print("⚡ BREAKING THE LOOP: FORZANDO DECISIONES EN ru-BART")
    print("=========================================================")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(AESOP_MODEL_PATH, use_fast=False)
    tokenizer.src_lang = "ru_RU"
    forced_id = tokenizer.lang_code_to_id["ru_RU"]
    
    model = AutoModelForSeq2SeqLM.from_pretrained(AESOP_MODEL_PATH).to(device)
    model.eval()
    
    oracion = "Проксимальный край чешуйки асимметричный."
    
    # Extraer el árbol usando la librería nativa de Brandeis sin NLTK intermedio
    parser = russian_parsetree_extractor()
    tmp_file = "tmp_break.txt"
    with open(tmp_file, "w", encoding="utf-8") as f: f.write(oracion + "\n")
    _, full_trees = parser.run(tmp_file, progress_bar=None)
    if os.path.exists(tmp_file): os.remove(tmp_file)
    
    tree_src = full_trees[0].strip()
    tree_tgt = tree_src  # Para probar el Baseline puro
    
    # Probamos el formato nativo exacto de paso1_5_generar_ruido.py (sin espacios extras)
    prompt = f"{oracion}{AESOP_SEPARATOR}{tree_src}{AESOP_SEPARATOR}{tree_tgt}"
    inputs = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=640).to(device)
    
    print("\n🎬 Generando CON Penalizaciones de Repetición...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_id,
            max_length=256,
            num_beams=4,
            repetition_penalty=1.3,      # 🌟 Detiene el bucle de "ОПОПОПОП"
            no_repeat_ngram_size=3,       # 🌟 Prohíbe repetir estructuras cíclicas
            early_stopping=True
        )
        
    decoded_raw = tokenizer.decode(outputs[0], skip_special_tokens=False)
    print(f"\n1. RAW OUTPUT DE BART CORREGIDO:\n   {decoded_raw}")
    
    paraphrase = decoded_raw
    if AESOP_SEPARATOR in decoded_raw:
        paraphrase = decoded_raw.rsplit(AESOP_SEPARATOR, 1)[1]
    paraphrase = paraphrase.replace("</s>", "").strip()
    
    print(f"\n2. PARÁFRASIS EXTRAÍDA:\n   {paraphrase}")
    print(f"3. PARÁFRASIS SANITIZADA (FILTRO 1.6):\n   \"{limpiar_basura_sintactica(paraphrase)}\"")
    print("=========================================================")

if __name__ == "__main__":
    main()

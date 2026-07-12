import os
import sys
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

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
    print("🔍 VERIFICACIÓN DE INFERENCIA RE-ALINEADA (CON ESPACIOS FIEL)")
    print("=========================================================")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(AESOP_MODEL_PATH, use_fast=False)
    tokenizer.src_lang = "ru_RU"
    forced_id = tokenizer.lang_code_to_id["ru_RU"]
    
    model = AutoModelForSeq2SeqLM.from_pretrained(AESOP_MODEL_PATH).to(device)
    model.eval()
    
    oracion = "Проксимальный край чешуйки асимметричный."
    tree_src = "(ПРД (СКЗ (ДОП (ОПР асимметричный) (ДОП чешуйки)) (СКЗ (ОПР Проксимальный) (С-СКЗ (СКЗ край)))) (ЗП .))"
    
    # 🏛️ REGLA DE ORO DE TU PASO 1.5: Baseline usa el árbol intacto como target
    tree_tgt = tree_src 
    
    # 🚀 LA CLAVE: Añadir los espacios reglamentarios antes y después del separador
    prompt = f"{oracion} {AESOP_SEPARATOR} {tree_src} {AESOP_SEPARATOR} {tree_tgt}"
    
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
    print(f"1. RAW OUTPUT DE NUEVO PROMPT:\n   {decoded_raw}")
    
    paraphrase = decoded_raw
    if AESOP_SEPARATOR in decoded_raw:
        paraphrase = decoded_raw.rsplit(AESOP_SEPARATOR, 1)[1]
    paraphrase = paraphrase.replace("</s>", "").strip()
    
    print(f"\n2. PARÁFRASIS EXTRAÍDA:\n   {paraphrase}")
    print(f"\n3. PARÁFRASIS DESTILADA (FILTRO 1.6):\n   {limpiar_basura_sintactica(paraphrase)}")
    print("=========================================================")

if __name__ == "__main__":
    main()

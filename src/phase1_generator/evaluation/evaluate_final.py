#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import logging
import torch
import numpy as np
import json
import gc
import re  # Necesario para la limpieza robusta
from tqdm import tqdm
from argparse import ArgumentParser
from transformers import MBartTokenizer, AutoModelForSeq2SeqLM
import evaluate

# Usamos rouge_score porque permite customizar el tokenizador (vital para Ruso)
from rouge_score import rouge_scorer
from bert_score import BERTScorer

# Configuración de Logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Token separador global
AESOP_SEPARATOR = "##SEP##"

def parse_args():
    parser = ArgumentParser(description="Evaluar modelos AESOP con métricas robustas.")
    parser.add_argument("--model_path", type=str, required=True, help="Ruta al modelo entrenado.")
    parser.add_argument("--test_source", type=str, required=True, help="Ruta al archivo test.source")
    parser.add_argument("--test_target", type=str, required=True, help="Ruta al archivo test.target")
    parser.add_argument("--output_dir", type=str, required=True, help="Directorio para resultados.")
    parser.add_argument("--experiment_name", type=str, default="experiment", help="Nombre del experimento.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size para inferencia.")
    parser.add_argument("--max_src", type=int, default=640, help="Longitud máxima de entrada.")
    parser.add_argument("--max_tgt", type=int, default=128, help="Longitud máxima de generación.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

def load_test_data(source_file, target_file):
    """Carga y preprocesa los datos de test asegurando alineación."""
    logger.info(f"📂 Cargando datos de test...")
    try:
        with open(source_file, 'r', encoding='utf-8') as f:
            # Quitamos el separador <sep> para que el modelo reciba input limpio o con el formato que espera
            src = [l.strip().replace("<sep>", f" {AESOP_SEPARATOR} ") for l in f.readlines()]
            
        with open(target_file, 'r', encoding='utf-8') as f:
            # En el target file, a veces viene "árbol <sep> paráfrasis".
            # Aquí cargamos la línea cruda, la limpieza se hace después.
            tgt = [l.strip() for l in f.readlines()]

        # Asegurar consistencia de longitudes
        min_len = min(len(src), len(tgt))
        if len(src) != len(tgt):
            logger.warning(f"⚠️ Discrepancia: SRC={len(src)} vs TGT={len(tgt)}. Recortando a {min_len}.")

        return src[:min_len], tgt[:min_len]
    except Exception as e:
        logger.error(f"❌ Error cargando datos: {e}")
        sys.exit(1)

def clean_raw_output(text):
    """
    SUPER LIMPIEZA V6:
    1. Prioriza división por token especial.
    2. Usa Regex para cortar árboles sintácticos rotos.
    3. Limpia comillas rusas e inglesas.
    """
    text = text.strip()
    paraphrase = text
    
    # ESTRATEGIA 1: Separador explícito
    if AESOP_SEPARATOR in text:
        parts = text.split(AESOP_SEPARATOR)
        if len(parts) > 1:
            paraphrase = parts[-1].strip()
            
    # ESTRATEGIA 2: Regex para estructura de árbol (fallback)
    # Busca cierres de paréntesis )) seguidos de espacios o fin de línea
    else:
        try:
            parts = re.split(r'\s*\)\)\)?\s*', text)
            paraphrase = parts[-1].strip()
        except:
            pass # Mantener texto original si falla
            
    # LIMPIEZA DE COMILLAS (Rusas «» e Inglesas "")
    if (paraphrase.startswith('"') and paraphrase.endswith('"')) or \
       (paraphrase.startswith('«') and paraphrase.endswith('»')):
        paraphrase = paraphrase[1:-1]

    return paraphrase.strip()

# Clase Tokenizer simple para ROUGE en Ruso
class SimpleTokenizer:
    def tokenize(self, text):
        return text.split()

def calculate_metrics(predictions, references, lang="ru", device="cuda"):
    """
    Calcula métricas manteniendo alineación estricta (sin borrar vacíos).
    """
    metrics = {}

    # --- 1. ROUGE (Con SimpleTokenizer y RougeScorer) ---
    logger.info("📊 Calculando ROUGE (alineado)...")
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False, tokenizer=SimpleTokenizer())
    
    # Reemplazamos vacíos por token placeholder para no romper ROUGE ni desalinear
    preds_safe = [p if p else "<empty>" for p in predictions]
    refs_safe = [r if r else "<empty>" for r in references]
    
    rouge_1, rouge_2, rouge_l = [], [], []
    
    for p, r in zip(preds_safe, refs_safe):
        scores = scorer.score(r, p)
        rouge_1.append(scores['rouge1'].fmeasure)
        rouge_2.append(scores['rouge2'].fmeasure)
        rouge_l.append(scores['rougeL'].fmeasure)
        
    metrics["rouge1"] = round(np.mean(rouge_1) * 100, 4)
    metrics["rouge2"] = round(np.mean(rouge_2) * 100, 4)
    metrics["rougeL"] = round(np.mean(rouge_l) * 100, 4)

    # --- 2. SacreBLEU ---
    logger.info("📊 Calculando SacreBLEU...")
    try:
        sacrebleu = evaluate.load("sacrebleu")
        # SacreBLEU espera referencias como lista de listas [[ref1], [ref2]...]
        refs_formatted = [[r] for r in references]
        bleu_res = sacrebleu.compute(predictions=predictions, references=refs_formatted)
        metrics["bleu"] = round(bleu_res["score"], 4)
    except Exception as e:
        logger.error(f"Error en BLEU: {e}")
        metrics["bleu"] = 0.0

    # --- 3. BERTScore ---
    logger.info("📊 Calculando BERTScore...")
    try:
        # Usamos la librería nativa BERTScorer para control total
        bert_scorer = BERTScorer(lang=lang, rescale_with_baseline=False, device=device)
        P, R, F1 = bert_scorer.score(predictions, references, batch_size=32)
        metrics["bertscore_f1"] = round(F1.mean().item() * 100, 4)
    except Exception as e:
        logger.error(f"⚠️ Error calculando BERTScore: {e}")
        metrics["bertscore_f1"] = 0.0

    return metrics

def main():
    args = parse_args()

    logger.info(f"🚀 === EVALUACIÓN FINAL MEJORADA: {args.experiment_name} ===")
    logger.info(f"⚙️ Modelo: {args.model_path}")

    # 1. Cargar Tokenizer y Modelo
    try:
        tokenizer = MBartTokenizer.from_pretrained(args.model_path, src_lang="ru_RU", tgt_lang="ru_RU")
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path).to(args.device)
        model.eval()
    except Exception as e:
        logger.error(f"Error cargando modelo: {e}")
        return

    # 2. Cargar Datos
    src_lines, tgt_lines_raw = load_test_data(args.test_source, args.test_target)
    
    # Extraer referencias limpias desde el archivo target (usando la misma limpieza)
    # A veces el target file tiene "<sep>" y a veces no. Asumimos que la paráfrasis está al final.
    references = []
    for line in tgt_lines_raw:
        # Intentar separar si existe el separador, sino usar la línea entera
        if "<sep>" in line:
            clean_ref = line.split("<sep>")[-1].strip()
        elif AESOP_SEPARATOR in line:
            clean_ref = line.split(AESOP_SEPARATOR)[-1].strip()
        else:
            clean_ref = line
        
        # Limpieza final de la referencia (comillas, etc)
        references.append(clean_raw_output(clean_ref))

    logger.info(f"🧪 Total ejemplos a evaluar: {len(src_lines)}")

    # 3. Inferencia
    generated_raw = []
    
    # Barra de progreso
    for i in tqdm(range(0, len(src_lines), args.batch_size), desc="Generando"):
        batch_src = src_lines[i : i + args.batch_size]
        
        inputs = tokenizer(
            batch_src,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_src
        ).to(args.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_length=args.max_tgt,
                num_beams=4,
                early_stopping=True
            )

        batch_decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        generated_raw.extend(batch_decoded)

    # 4. Limpieza de Predicciones (Aplicando Super Limpieza)
    predictions = [clean_raw_output(pred) for pred in generated_raw]

    # 5. Guardar Ejemplos
    os.makedirs(args.output_dir, exist_ok=True)
    examples_file = os.path.join(args.output_dir, f"{args.experiment_name}_examples.txt")
    with open(examples_file, "w", encoding="utf-8") as f:
        for i in range(min(50, len(predictions))):
            f.write(f"SRC:  {src_lines[i]}\n")
            f.write(f"REF:  {references[i]}\n")
            f.write(f"PRED: {predictions[i]}\n")
            f.write(f"RAW:  {generated_raw[i]}\n") # Guardamos raw para debug
            f.write("-" * 40 + "\n")
    logger.info(f"💾 Ejemplos guardados en: {examples_file}")

    # 6. Cálculo de Métricas
    metrics = calculate_metrics(predictions, references, lang="ru", device=args.device)

    # 7. Guardar Resultados JSON
    results_file = os.path.join(args.output_dir, f"{args.experiment_name}_metrics.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    logger.info("🏆 RESULTADOS FINALES:")
    for k, v in metrics.items():
        logger.info(f"   {k}: {v}")

    # Limpieza memoria
    del model
    del tokenizer
    if args.device == "cuda":
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    main()

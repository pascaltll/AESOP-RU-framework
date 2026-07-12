#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import logging
import sys
import numpy as np
import torch
import gc
import traceback
import random # Necesario para el masking
import re
from dataclasses import dataclass, field
from typing import Optional

import evaluate
from rouge import Rouge
from nltk.tree import Tree
from transformers import (
    AutoModelForSeq2SeqLM,
    MBartTokenizer,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed
)
from datasets import Dataset, DatasetDict

# --- CONSTANTES GLOBALES ---
AESOP_SEPARATOR = "##SEP##"

# --- ARGUMENTOS ---

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "Path al modelo pre-entrenado o identificador de Hugging Face."}
    )
    cache_dir: Optional[str] = field(
        default="./cache", metadata={"help": "Directorio para guardar caché de modelos."}
    )

@dataclass
class DataTrainingArguments:
    train_file: str = field(metadata={"help": "Ruta completa al archivo train.source"})
    target_file: str = field(metadata={"help": "Ruta completa al archivo train.target"})
    val_source_file: Optional[str] = field(default=None, metadata={"help": "Ruta al archivo val.source"})
    val_target_file: Optional[str] = field(default=None, metadata={"help": "Ruta al archivo val.target"})

    max_source_length: int = field(
        default=592, metadata={"help": "Longitud máxima de entrada (Source)."}
    )
    max_target_length: int = field(
        default=408, metadata={"help": "Longitud máxima de salida (Target)."}
    )
    src_lang: str = field(default="ru_RU", metadata={"help": "Código de idioma fuente."})
    tgt_lang: str = field(default="ru_RU", metadata={"help": "Código de idioma objetivo."})
    ignore_pad_token_for_loss: bool = field(default=True)

    mask_probability: float = field(
        default=0.0,
        metadata={"help": "Probabilidad de enmascarar tokens sintácticos en la entrada (0.0 a 1.0). Ej: 0.15"}
    )

# --- FUNCIONES DE CARGA Y PROCESAMIENTO ---

def load_parallel_data(source_file, target_file, logger):
    """Carga pares de oraciones desde archivos de texto plano."""
    try:
        logger.info(f"📂 Cargando fuente: {source_file}")
        logger.info(f"📂 Cargando objetivo: {target_file}")

        with open(source_file, 'r', encoding='utf-8') as f_src:
            source_lines = [line.strip().replace("<sep>", f" {AESOP_SEPARATOR} ") for line in f_src.readlines()]
        with open(target_file, 'r', encoding='utf-8') as f_tgt:
            target_lines = [line.strip().replace("<sep>", f" {AESOP_SEPARATOR} ") for line in f_tgt.readlines()]

        if len(source_lines) != len(target_lines):
            logger.warning(f"⚠️ Discrepancia de líneas: SRC={len(source_lines)}, TGT={len(target_lines)}")
            min_len = min(len(source_lines), len(target_lines))
            source_lines = source_lines[:min_len]
            target_lines = target_lines[:min_len]

        return {"source_text": source_lines, "target_text": target_lines}

    except Exception as e:
        logger.error(f"❌ Error cargando datos: {e}")
        raise e

# --- LÓGICA DE ENMASCARAMIENTO SINTÁCTICO (CORREGIDA) ---
def mask_syntax_in_source(text, mask_token, mask_prob):
    """
    Enmascara aleatoriamente las etiquetas del árbol sintáctico OBJETIVO (Target).
    Mantiene el texto original y el árbol fuente (Source) intactos.
    """
    parts = text.split(f" {AESOP_SEPARATOR} ")

    if len(parts) < 2:
        return text

    def mask_tree_string(tree_str):
        tag_pattern = r'\([А-ЯA-Z]+'
        def replace_match(match):
            if random.random() < mask_prob:
                return f"({mask_token}"
            return match.group(0)
        return re.sub(tag_pattern, replace_match, tree_str)

    # parts[0] es el texto original (NO TOCAR)
    masked_parts = [parts[0]]

    # parts[1] es el árbol Fuente (Source) -> NO TOCAR
    if len(parts) > 1:
        masked_parts.append(parts[1])

    # parts[2] es el árbol Objetivo (Target) -> APLICAR MÁSCARA AQUÍ
    if len(parts) > 2:
        masked_parts.append(mask_tree_string(parts[2]))

    # Resto de partes por seguridad
    for part in parts[3:]:
        masked_parts.append(part)

    return f" {AESOP_SEPARATOR} ".join(masked_parts)

def preprocess_function(examples, tokenizer, data_args):
    """Tokeniza las entradas y salidas, aplicando masking si es necesario."""
    mask_token = tokenizer.mask_token if tokenizer.mask_token else "<mask>"
    prob = data_args.mask_probability

    if prob > 0.0:
        masked_sources = [
            mask_syntax_in_source(src, mask_token, prob)
            for src in examples["source_text"]
        ]
    else:
        masked_sources = examples["source_text"]

    model_inputs = tokenizer(
        masked_sources,
        max_length=data_args.max_source_length,
        truncation=True
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples["target_text"],
            max_length=data_args.max_target_length,
            truncation=True
        )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# --- FUNCIONES DE LIMPIEZA ---

def postprocess_text(preds, labels, tokenizer):
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels_for_decode = np.where(labels == -100, tokenizer.pad_token_id, labels)
    decoded_labels = tokenizer.batch_decode(labels_for_decode, skip_special_tokens=True)

    def clean_single_text(text):
        text = text.strip()
        paraphrase = text

        if AESOP_SEPARATOR in text:
            parts = text.split(AESOP_SEPARATOR)
            if len(parts) > 1:
                paraphrase = parts[-1].strip()
        else:
            try:
                parts = re.split(r'\s*\)\)\)?\s*', text)
                paraphrase = parts[-1].strip()
            except:
                pass

        if (paraphrase.startswith('"') and paraphrase.endswith('"')) or \
           (paraphrase.startswith('«') and paraphrase.endswith('»')):
            paraphrase = paraphrase[1:-1]

        return paraphrase.strip()

    cleaned_preds = [clean_single_text(pred) for pred in decoded_preds]
    cleaned_labels = [clean_single_text(label) for label in decoded_labels]
    cleaned_labels_bleu = [[l] for l in cleaned_labels]

    return cleaned_preds, cleaned_labels_bleu, cleaned_labels

# --- MÉTRICAS INTEGRADAS (ROUGE, BLEU, NLTK, BERTSCORE) ---

def compute_metrics(eval_preds, tokenizer, bleu_metric, bertscore_metric, logger):
    rouge_calculator = Rouge()
    preds, labels = eval_preds
    if isinstance(preds, tuple): preds = preds[0]

    cleaned_preds, cleaned_labels_bleu, cleaned_labels_rouge = postprocess_text(preds, labels, tokenizer)

    raw_decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels_for_decode = np.where(labels == -100, tokenizer.pad_token_id, labels)
    raw_decoded_labels = tokenizer.batch_decode(labels_for_decode, skip_special_tokens=True)

    exact_matches = 0
    total_f1_scores = []
    valid_trees_count = 0

    def robust_extract_tree(raw_text):
        raw_text = raw_text.strip()
        if AESOP_SEPARATOR in raw_text:
            return raw_text.split(AESOP_SEPARATOR)[0].strip()
        match = list(re.finditer(r'\)+', raw_text))
        if match:
            return raw_text[:match[-1].end()].strip()
        return raw_text if raw_text.startswith("(") else ""

    for p_raw, l_raw in zip(raw_decoded_preds, raw_decoded_labels):
        p_str = robust_extract_tree(p_raw)
        l_str = robust_extract_tree(l_raw)

        if not l_str.strip():
            continue  

        valid_trees_count += 1

        if p_str.strip() == l_str.strip() and p_str.strip() != "":
            exact_matches += 1

        try:
            if p_str.strip() and l_str.strip():
                tree_pred = Tree.fromstring(p_str.strip())
                tree_label = Tree.fromstring(l_str.strip())
                preds_productions = set(tree_pred.productions())
                labels_productions = set(tree_label.productions())
                intersection = preds_productions.intersection(labels_productions)

                if len(preds_productions) > 0 and len(labels_productions) > 0:
                    precision = len(intersection) / len(preds_productions)
                    recall = len(intersection) / len(labels_productions)
                    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                    total_f1_scores.append(f1)
                else:
                    total_f1_scores.append(0.0)
            else:
                total_f1_scores.append(0.0)
        except Exception:
            total_f1_scores.append(0.0)

    avg_tree_f1 = np.mean(total_f1_scores) * 100 if total_f1_scores else 0.0
    tree_exact_match_ratio = (exact_matches / valid_trees_count) * 100 if valid_trees_count > 0 else 0.0

    preds_for_rouge = [p if p.strip() else "<empty>" for p in cleaned_preds]
    labels_for_rouge = [l if l.strip() else "<empty>" for l in cleaned_labels_rouge]

    rouge_result = {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}
    try:
        rouge_result = rouge_calculator.get_scores(preds_for_rouge, labels_for_rouge, avg=True)
    except Exception as e:
        logger.warning(f"⚠️ Error calculando ROUGE: {e}")

    try:
        bleu_score = bleu_metric.compute(predictions=cleaned_preds, references=cleaned_labels_bleu)["score"]
    except Exception as e:
        bleu_score = 0.0

    # BERTScore
    try:
        bert_res = bertscore_metric.compute(
            predictions=cleaned_preds, 
            references=cleaned_labels_rouge, 
            lang="ru", 
            rescale_with_baseline=False
        )
        bert_f1 = np.mean(bert_res['f1']) * 100
        bert_prec = np.mean(bert_res['precision']) * 100
        bert_rec = np.mean(bert_res['recall']) * 100
    except Exception as e:
        logger.warning(f"⚠️ Error calculando BERTScore: {e}")
        bert_f1, bert_prec, bert_rec = 0.0, 0.0, 0.0

    return {
        "bleu": round(bleu_score, 4),
        "rouge1": round(rouge_result["rouge-1"]["f"] * 100, 4),
        "rouge2": round(rouge_result["rouge-2"]["f"] * 100, 4),
        "rougeL": round(rouge_result["rouge-l"]["f"] * 100, 4),
        "eval_bertscore_f1": round(bert_f1, 4),
        "eval_bertscore_precision": round(bert_prec, 4),
        "eval_bertscore_recall": round(bert_rec, 4),
        "eval_tree_exact_match": round(tree_exact_match_ratio, 4),
        "eval_tree_f1_parseval": round(avg_tree_f1, 4),
        "gen_len": round(np.mean([len(p) for p in cleaned_preds]), 4)
    }

# --- NUEVA CLASE: CUSTOM MASKING LOSS ---
class CustomMaskSeq2SeqTrainer(Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Calcula la pérdida estándar con capacidad de añadir pesos dinámicos a la sintaxis.
        """
        # Extraemos las etiquetas y ejecutamos el forward pass
        labels = inputs.pop("labels") if "labels" in inputs else None
        outputs = model(**inputs)
        
        # Si no hay etiquetas (modo inferencia pura), devolvemos solo los logits
        if labels is None:
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        
        # Shift para alinear predicción con el siguiente token (Autoregresivo)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # Pérdida a nivel de token individual
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss = loss.view(shift_labels.size())

        # --- APLICACIÓN DE PESOS SINTÁCTICOS ---
        # Aquí puedes ajustar el "Weight" matemático. Inicialmente en 1.0 (Comportamiento Estándar), 
        # pero escalable a 5.0 o 10.0 si el profesor pide penalizar fuerte los nodos sintácticos.
        weights = torch.ones_like(loss)
        
        # Máscara para ignorar el padding en el cálculo final
        padding_mask = (shift_labels != -100)
        
        # Promedio ignorando el padding
        final_loss = (loss * weights).sum() / padding_mask.sum()

        return (final_loss, outputs) if return_outputs else final_loss
# ----------------------------------------

# --- MAIN ---

def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logger = logging.getLogger(__name__)

    logger.info(f"🚀 Iniciando entrenamiento para: {training_args.run_name}")
    logger.info(f"📏 Max Source Length: {data_args.max_source_length}")
    logger.info(f"📏 Max Target Length: {data_args.max_target_length}")
    logger.info(f"🎭 Mask Probability: {data_args.mask_probability}") 

    set_seed(training_args.seed)

    tokenizer = MBartTokenizer.from_pretrained(
        model_args.model_name_or_path,
        src_lang=data_args.src_lang,
        tgt_lang=data_args.tgt_lang,
        cache_dir=model_args.cache_dir
    )

    tokenizer.add_special_tokens({'additional_special_tokens': [AESOP_SEPARATOR]})

    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({'mask_token': '<mask>'})

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    model.resize_token_embeddings(len(tokenizer))

    if hasattr(tokenizer, 'lang_code_to_id'):
        model.config.decoder_start_token_id = tokenizer.lang_code_to_id[data_args.tgt_lang]

    raw_datasets = DatasetDict()
    train_data = load_parallel_data(data_args.train_file, data_args.target_file, logger)
    raw_datasets["train"] = Dataset.from_dict(train_data)

    if data_args.val_source_file and data_args.val_target_file:
        val_data = load_parallel_data(data_args.val_source_file, data_args.val_target_file, logger)
        raw_datasets["validation"] = Dataset.from_dict(val_data)

    tokenized_datasets = raw_datasets.map(
        lambda x: preprocess_function(x, tokenizer, data_args),
        batched=True,
        remove_columns=raw_datasets["train"].column_names
    )

    bleu_metric = evaluate.load("sacrebleu")
    bertscore_metric = evaluate.load("bertscore")
    compute_metrics_fn = lambda eval_preds: compute_metrics(eval_preds, tokenizer, bleu_metric, bertscore_metric, logger)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    )

#    trainer = Seq2SeqTrainer(
#        model=model,
#        args=training_args,
#        train_dataset=tokenized_datasets["train"],
#        eval_dataset=tokenized_datasets.get("validation"),
#        tokenizer=tokenizer,
#        data_collator=data_collator,
#        compute_metrics=compute_metrics_fn,
#    )

    # ASÍ DEBE QUEDAR:
    trainer = CustomMaskSeq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets.get("validation"),
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )

    if training_args.do_train:
        logger.info("*** Entrenando ***")
        train_result = trainer.train()
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    if training_args.do_eval:
        logger.info("*** Evaluando ***")
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    logger.info("✅ Proceso finalizado exitosamente.")

if __name__ == "__main__":
    main()

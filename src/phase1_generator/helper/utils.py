import pandas as pd
from nltk.tree import Tree
import os
import re
import codecs
from numpy.random import choice
from rouge_score import rouge_scorer
import itertools
import sys
from copy import deepcopy
import ast
import logging
import numpy as np
import stanza
import torch
import time
from tqdm import tqdm

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Dynamic path addition for constituency-from-dependency
dependency_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'constituency-from-dependency')
if dependency_path not in sys.path:
    sys.path.append(dependency_path)
try:
    from dependency_parsing import spacy_json
    from constituency_tree_builder.creator import dependency_tree_to_constituency_tree
    from constituency_tree_builder.utils import json_to_dependency_tree
    print("✅ Módulos clave importados.")
except ImportError as e:
    print(f"❌ Error de Importación: {e}")
    sys.exit(1)

# --- CONFIGURACIÓN AESOP ---
AESOP_CONFIG = {
    'rouge_weights': [0.4, 0.3, 0.3],
    'adaptive_k': 5,
    'adaptive_m': 10,
    'heights': [0, 2, 3, 4],
    'max_source_length': 128,
    'max_target_length': 62,
}

# --- FUNCIONES DE MANIPULACIÓN DE ÁRBOLES ---
def deleaf(parse_string):
    """Versión robusta de deleaf"""
    try:
        parse_string = parse_string.strip()
        if not parse_string or parse_string == "()":
            return "(ROOT)"
        
        def remove_leaf_content(s):
            pattern = r'\(([^()]+?)\)'
            
            def replace_leaf(match):
                content = match.group(1).strip()
                if re.match(r'^[A-Z][A-Z0-9-]*$', content):
                    return f'({content})'
                else:
                    parts = content.split()
                    if len(parts) > 1 and parts[0].isupper():
                        return f'({parts[0]})'
                    else:
                        return '()'
        
            result = re.sub(pattern, replace_leaf, s)
            return result
        
        previous = parse_string
        current = remove_leaf_content(parse_string)
        
        while current != previous:
            previous = current
            current = remove_leaf_content(current)
        
        cleaned = re.sub(r'\s+', ' ', current).strip()
        if not cleaned or cleaned == "()":
            return "(ROOT)"
        
        return cleaned
        
    except Exception as e:
        logging.warning(f"Error en deleaf robusto: {e}")
        return "(ROOT)"

def prune_tree_aesop_style(parse_string, height):
    """Poda AESOP - Versión corregida"""
    if height == 0:
        return parse_string
    
    try:
        parse_string = parse_string.strip()
        if not parse_string or parse_string == "()":
            return "()"
        
        tree = Tree.fromstring(parse_string)
        
        def prune_recursive(node, current_depth):
            if current_depth >= height:
                if isinstance(node, Tree):
                    return Tree(node.label(), [])
                return node
            
            if isinstance(node, Tree):
                new_children = []
                for child in node:
                    pruned_child = prune_recursive(child, current_depth + 1)
                    if pruned_child is not None:
                        new_children.append(pruned_child)
                
                if new_children:
                    return Tree(node.label(), new_children)
                else:
                    return Tree(node.label(), [])
            
            return node
        
        pruned_tree = prune_recursive(tree, 0)
        
        if pruned_tree:
            result = pruned_tree.pformat(margin=10000, parens=[" ( ", " ) "])
            result = re.sub(r'\s+', ' ', result).strip()
            return result
        else:
            return "()"
    
    except Exception as e:
        logging.error(f"Error en poda AESOP H{height}: {e}")
        return "(ROOT)"

def format_constituency_tree(ctree):
    """Formatea el árbol de constituyentes"""
    ctree = deepcopy(ctree)
    nodes = [ctree]
    while nodes:
        node = nodes.pop()
        for key in filter(lambda x: not x.startswith("_"), node.keys()):
            nodes.append(node[key])
        node["type"] = node.pop("_type")
        if "_token" in node:
            token = node.pop("_token")
            node["text"] = token["text"]
    return ctree

def map_to_ptb_label(label):
    """Mapea etiquetas personalizadas a etiquetas PTB."""
    label_map = {
        "sentence": "ROOT",
        "core": "S",
        "predicate": "VP",
        "object": "NP",
        "subject": "NP",
        "subordinative": "SBAR",
        "subordinative-conjunction": "IN",
        "compound-predicate": "VP",
        "coordinative-conjunction": "CC",
        "definition": "NP",
        "restrictive-particle": "RB",
        "endpunct": ".",
    }
    return label_map.get(label.upper(), label.upper())

def constituency_dict_to_ptb(tree_dict, level=0):
    """Convierte diccionario de constituyentes a formato Penn Treebank"""
    if "text" in tree_dict:
        return f"({map_to_ptb_label(tree_dict['type'])} {tree_dict['text']})"
    children_ptb = []
    for key in sorted(tree_dict.keys()):
        if key != "type":
            child_ptb = constituency_dict_to_ptb(tree_dict[key], level + 1)
            children_ptb.append(child_ptb)
    return f"({map_to_ptb_label(tree_dict['type'])} {' '.join(children_ptb)})" if children_ptb else f"({map_to_ptb_label(tree_dict['type'])})"

# --- CLASE PRINCIPAL DE PARSING CON PROGRESO ---
class russian_parsetree_extractor:
    def __init__(self, gpu_id=0):
        self.stats = {
            'total_processed': 0,
            'successful_parses': 0,
            'failed_parses': 0,
            'start_time': None,
            'estimated_time': None
        }
        self.gpu_id = gpu_id
        
        # Configurar GPU
        torch.cuda.set_device(gpu_id)
        logging.info(f"Inicializando parser en GPU {gpu_id}")
        
        # Cargar pipeline Stanza una sola vez
        try:
            self.nlp = stanza.Pipeline(
                lang='ru', 
                processors='tokenize,pos,lemma,depparse,ner', 
                use_gpu=True, 
                device=f'cuda:{gpu_id}',
                batch_size=16,
                logging_level='WARN'
            )
            logging.info(f"✅ Pipeline Stanza cargado en GPU {gpu_id}")
        except Exception as e:
            logging.error(f"❌ Error cargando Stanza: {e}")
            raise

    def process_single_sentence(self, sentence, sentence_id):
        """Procesa una sola oración de forma robusta"""
        try:
            if not sentence.strip():
                return "(ROOT)", "(ROOT)"
            
            # Limpiar oración
            sentence_clean = sentence.replace('za', 'за').strip()
            if len(sentence_clean.split()) > 100:
                sentence_clean = ' '.join(sentence_clean.split()[:50])
            
            # Procesar con Stanza
            doc = self.nlp(sentence_clean)
            
            # Convertir a JSON de dependencias
            ds_json = spacy_json(sentence_clean)
            dependency_tree = json_to_dependency_tree(ds_json)
            constituency_tree_dict = dependency_tree_to_constituency_tree(dependency_tree)
            formatted_tree = format_constituency_tree(constituency_tree_dict)
            ptb_string = constituency_dict_to_ptb(formatted_tree)
            
            # Validar resultado
            if ptb_string and ptb_string != "()" and len(ptb_string) > 10:
                pure_parse = deleaf(ptb_string)
                if pure_parse and pure_parse != "()":
                    return pure_parse, ptb_string
            
            return "(ROOT)", "(ROOT)"
            
        except Exception as e:
            logging.warning(f"Error procesando oración {sentence_id}: {e}")
            return "(ROOT)", "(ROOT)"

    def run(self, file_path, progress_bar=None):
        """Ejecuta parsing en un archivo completo con barra de progreso"""
        logging.info(f"📖 Cargando archivo: {file_path}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                sentences = [line.strip() for line in f if line.strip()]
            
            if not sentences:
                logging.warning(f"Archivo vacío: {file_path}")
                return ["(ROOT)"] * len(sentences), ["(ROOT)"] * len(sentences)
                
            logging.info(f"📝 Procesando {len(sentences)} oraciones en GPU {self.gpu_id}")
            
            pure_parses = []
            full_parses = []
            
            # Inicializar tiempo
            self.stats['start_time'] = time.time()
            start_time = self.stats['start_time']
            
            # Crear barra de progreso si no se proporciona
            if progress_bar is None:
                progress_bar = tqdm(total=len(sentences), desc=f"GPU{self.gpu_id} Parsing", 
                                  unit="sent", ncols=100, position=self.gpu_id)
            
            # Procesamiento secuencial con barra de progreso
            for i, sentence in enumerate(sentences):
                self.stats['total_processed'] += 1
                
                # Calcular tiempo estimado
                if i > 0 and i % 10 == 0:
                    elapsed = time.time() - start_time
                    sentences_per_second = i / elapsed
                    remaining_time = (len(sentences) - i) / sentences_per_second if sentences_per_second > 0 else 0
                    
                    # Actualizar barra de progreso
                    progress_bar.set_postfix({
                        'ETA': f"{remaining_time:.1f}s",
                        'SPS': f"{sentences_per_second:.1f}",
                        'Success': f"{self.stats['successful_parses']}/{i}"
                    })
                
                pure_parse, full_parse = self.process_single_sentence(sentence, i+1)
                pure_parses.append(pure_parse)
                full_parses.append(full_parse)
                
                if pure_parse != "(ROOT)":
                    self.stats['successful_parses'] += 1
                else:
                    self.stats['failed_parses'] += 1
                
                progress_bar.update(1)
                
                # Liberar memoria periódicamente
                if i % 100 == 0:
                    torch.cuda.empty_cache()
            
            progress_bar.close()
            
            # Estadísticas finales
            total_time = time.time() - start_time
            success_rate = (self.stats['successful_parses'] / self.stats['total_processed']) * 100
            logging.info(f"✅ Parsing completado en {total_time:.1f}s: {self.stats['successful_parses']}/{self.stats['total_processed']} ({success_rate:.1f}%) - {self.stats['total_processed']/total_time:.1f} oraciones/segundo")
            
            return pure_parses, full_parses
            
        except Exception as e:
            logging.error(f"❌ Error procesando archivo {file_path}: {e}")
            if progress_bar:
                progress_bar.close()
            return ["(ROOT)"] * len(sentences), ["(ROOT)"] * len(sentences)

    def cleanup(self):
        """Limpia recursos"""
        if hasattr(self, 'nlp'):
            del self.nlp
        torch.cuda.empty_cache()

# ... (el resto de las funciones se mantienen igual)
def validate_aesop_format(source_line, target_line):
    """Valida el formato específico de AESOP"""
    try:
        source_parts = source_line.split('<sep>')
        target_parts = target_line.split('<sep>')
        
        if len(source_parts) != 3:
            return False, f"Source debe tener exactamente 3 partes: {len(source_parts)}"
        if len(target_parts) != 2:
            return False, f"Target debe tener exactamente 2 partes: {len(target_parts)}"
        
        src_sentence, src_full_parse, target_pruned_parse = source_parts
        target_pruned_parse_dup, paraphrase = target_parts
        
        for parse in [src_full_parse, target_pruned_parse, target_pruned_parse_dup]:
            parse = parse.strip()
            if not parse.startswith('(') or not parse.endswith(')'):
                return False, f"Parse inválido: {parse[:50]}..."
        
        if target_pruned_parse != target_pruned_parse_dup:
            return False, "Target parse duplicado no coincide"
        
        if not src_sentence.strip() or not paraphrase.strip():
            return False, "Oración fuente o paráfrasis vacía"
            
        return True, "Formato AESOP válido"
        
    except Exception as e:
        return False, f"Error en validación: {e}"

def rouge_score_single(reference, candidate):
    """Calcula ROUGE entre dos strings individuales"""
    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference, candidate)
        return scores['rouge1'].fmeasure, scores['rouge2'].fmeasure, scores['rougeL'].fmeasure
    except Exception as e:
        logging.warning(f"Error calculando ROUGE: {e}")
        return 0.0, 0.0, 0.0

def aesop_adaptive_selection(level_dict, freq_dict, src_parse_pruned, k=5, m=10):
    """Selección adaptativa AESOP"""
    all_parses = list(level_dict.keys())
    
    if not all_parses:
        logging.warning("No hay parses disponibles para selección adaptativa")
        return []
    
    similarities = []
    for candidate_parse in all_parses:
        if candidate_parse == src_parse_pruned:
            continue
            
        rouge1, rouge2, rougeL = rouge_score_single(src_parse_pruned, candidate_parse)
        similarity_score = (AESOP_CONFIG['rouge_weights'][0] * rouge1 + 
                          AESOP_CONFIG['rouge_weights'][1] * rouge2 + 
                          AESOP_CONFIG['rouge_weights'][2] * rougeL)
        
        similarities.append((candidate_parse, similarity_score))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_m_parses = [parse for parse, score in similarities[:m]]
    
    if not top_m_parses:
        logging.warning("No se encontraron parses similares")
        return []
    
    selected_target_parses = []
    
    for src_parse_candidate in top_m_parses:
        if src_parse_candidate in level_dict and src_parse_candidate in freq_dict:
            target_parses = level_dict[src_parse_candidate]
            target_freqs = freq_dict[src_parse_candidate]
            
            if not target_parses:
                continue
                
            total_freq = sum(target_freqs)
            if total_freq == 0:
                probabilities = [1.0 / len(target_freqs)] * len(target_freqs)
            else:
                probabilities = [freq / total_freq for freq in target_freqs]
            
            k_per_m = max(1, k // len(top_m_parses))
            
            try:
                sampled_indices = choice(
                    range(len(target_parses)), 
                    size=min(k_per_m, len(target_parses)), 
                    p=probabilities, 
                    replace=False
                )
                sampled_parses = [target_parses[i] for i in sampled_indices]
                selected_target_parses.extend(sampled_parses)
            except Exception as e:
                logging.warning(f"Error en muestreo: {e}")
                max_freq_idx = target_freqs.index(max(target_freqs))
                selected_target_parses.append(target_parses[max_freq_idx])
    
    result = selected_target_parses[:k]
    logging.info(f"Selección adaptativa: {len(result)} target parses seleccionados")
    return result

def load_frequency_stats_improved(output_dir, height):
    """Carga estadísticas de frecuencia - VERSIÓN CORREGIDA"""
    stats_file = f"{output_dir}/frequency_stats/freq_H{height}.txt"
    
    if not os.path.exists(stats_file):
        logging.warning(f"Archivo de estadísticas no encontrado: {stats_file}")
        return {}, {}
    
    level_dict = {}
    freq_dict = {}
    
    with open(stats_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or '\t' not in line:
                continue
                
            try:
                parts = line.split('\t')
                if len(parts) >= 3:
                    src_parse = parts[0].strip()
                    tgt_parse = parts[1].strip()
                    frequency = int(parts[2].strip())
                    
                    if src_parse not in level_dict:
                        level_dict[src_parse] = []
                    level_dict[src_parse].append(tgt_parse)
                    
                    if src_parse not in freq_dict:
                        freq_dict[src_parse] = []
                    freq_dict[src_parse].append(frequency)
                    
            except (ValueError, IndexError) as e:
                logging.warning(f"Línea {line_num} ignorada: {line} -> Error: {e}")
                continue
    
    logging.info(f"Cargadas estadísticas: {len(level_dict)} parses fuente únicos")
    return level_dict, freq_dict

# Alias para compatibilidad
load_frequency_stats = load_frequency_stats_improved

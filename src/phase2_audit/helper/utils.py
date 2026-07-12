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

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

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

AESOP_CONFIG = {
    'rouge_weights': [0.4, 0.3, 0.3],
    'adaptive_k': 5,
    'adaptive_m': 10,
    'heights': [0, 2, 3, 4],
    'max_source_length': 128,
    'max_target_length': 62,
}

def map_to_ptb_label(label):
    """Mapea las etiquetas internas de constituency-builder a las abreviaciones rusas oficiales de tu Fase 1"""
    label_map = {
        'root': 'ПРД', 'sentence': 'ПРД', 'core': 'ОСН', 'subject': 'ПОД',
        'predicate': 'СКЗ', 'object': 'ДОП', 'indirect-object': 'ДОП',
        'direct-object': 'ДОП', 'adverbial': 'ОБСТ', 'definition': 'ОПР',
        'preposition': 'ПРДЛ', 'endpunct': 'ЗП', 'punctuation': 'ЗП',
        'homogeneous-subjects': 'О-ПОД', 'homogeneous-predicates': 'О-СКЗ',
        'homogeneous-objects': 'О-ДОП', 'homogeneous-adverbials': 'О-ОБСТ',
        'subordinative': 'П-ПРД', 'introduction': 'ВВ',
        'introduction-sentence': 'ВВ-ПРД', 'direct-speech': 'П-РЕЧЬ',
        'compound-predicate': 'С-СКЗ', 'main-verb': 'ОСН-ГЛ', 'aux-verb': 'ВС-ГЛ',
        'comparative-clause': 'СР-ПРД', 'comparative-conjunction': 'СР-СОЮЗ',
        'adversative-conjunction': 'ПС', 'coordinative-conjunction': 'СС',
        'restrictive-particle': 'ОТР-ЧСТ'
    }
    return label_map.get(label.lower(), label.upper())

def deleaf(parse_string):
    """Versión robusta corregida para soportar caracteres Cirílicos [А-Я] extraída de tu notebook"""
    try:
        parse_string = parse_string.strip()
        if not parse_string or parse_string == "()":
            return "(ПРД)"

        def remove_leaf_content(s):
            pattern = r'\(([^()]+?)\)'

            def replace_leaf(match):
                content = match.group(1).strip()
                if re.match(r'^[А-ЯA-Z][А-ЯA-Z0-9-]*$', content):
                    return f'({content})'
                else:
                    parts = content.split()
                    if len(parts) > 1 and (parts[0].isupper() or re.match(r'^[А-Я-]+$', parts[0])):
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
        cleaned = cleaned.replace("()", "").replace("( ", "(").replace(" )", ")")
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        if not cleaned or cleaned == "()":
            return "(ПРД)"
        return cleaned

    except Exception as e:
        logging.warning(f"Error en deleaf robusto ruso: {e}")
        return "(ПРД)"

def prune_tree_aesop_style(parse_string, height):
    if height == 0: return parse_string
    try:
        parse_string = parse_string.strip()
        if not parse_string or parse_string == "()": return "()"
        tree = Tree.fromstring(parse_string)

        def prune_recursive(node, current_depth):
            if current_depth >= height:
                if isinstance(node, Tree): return Tree(node.label(), [])
                return node
            if isinstance(node, Tree):
                new_children = []
                for child in node:
                    pruned_child = prune_recursive(child, current_depth + 1)
                    if pruned_child is not None: new_children.append(pruned_child)
                return Tree(node.label(), new_children) if new_children else Tree(node.label(), [])
            return node

        pruned_tree = prune_recursive(tree, 0)
        if pruned_tree:
            result = pruned_tree.pformat(margin=10000, parens=[" ( ", " ) "])
            return re.sub(r'\s+', ' ', result).strip()
        return "()"
    except Exception as e:
        logging.error(f"Error en poda AESOP H{height}: {e}")
        return "(ПРД)"

def format_constituency_tree(ctree):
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

def constituency_dict_to_ptb(tree_dict, level=0):
    if "text" in tree_dict:
        return f"({map_to_ptb_label(tree_dict['type'])} {tree_dict['text']})"
    children_ptb = []
    for key in sorted(tree_dict.keys()):
        if key != "type":
            child_ptb = constituency_dict_to_ptb(tree_dict[key], level + 1)
            children_ptb.append(child_ptb)
    return f"({map_to_ptb_label(tree_dict['type'])} {' '.join(children_ptb)})" if children_ptb else f"({map_to_ptb_label(tree_dict['type'])})"

class russian_parsetree_extractor:
    def __init__(self, gpu_id=-1):
        self.stats = {'total_processed': 0, 'successful_parses': 0, 'failed_parses': 0, 'start_time': None}
        
        # 🚀 DETECCIÓN DINÁMICA DE HARDWARE
        self.use_gpu = torch.cuda.is_available()
        self.device = 'cuda' if self.use_gpu else 'cpu'
        
        try:
            self.nlp = stanza.Pipeline(
                lang='ru', processors='tokenize,pos,lemma,depparse,ner',
                use_gpu=self.use_gpu, device=self.device, batch_size=16, logging_level='WARN'
            )
            logging.info(f"✅ Pipeline Stanza ruso cargado correctamente en [{self.device.upper()}].")
        except Exception as e:
            logging.error(f"❌ Error cargando Stanza en {self.device}: {e}")
            raise

    def process_single_sentence(self, sentence, sentence_id):
        try:
            if not sentence.strip(): return "(ПРД)", "(ПРД)"
            sentence_clean = sentence.replace('za', 'за').strip()
            if len(sentence_clean.split()) > 100:
                sentence_clean = ' '.join(sentence_clean.split()[:50])

            ds_json = spacy_json(sentence_clean)
            dependency_tree = json_to_dependency_tree(ds_json)
            constituency_tree_dict = dependency_tree_to_constituency_tree(dependency_tree)
            formatted_tree = format_constituency_tree(constituency_tree_dict)
            ptb_string = constituency_dict_to_ptb(formatted_tree)

            if ptb_string and ptb_string != "()" and len(ptb_string) > 10:
                pure_parse = deleaf(ptb_string)
                if pure_parse and pure_parse != "()":
                    return pure_parse, ptb_string
            return "(ПРД)", "(ПРД)"
        except Exception as e:
            return "(ПРД)", "(ПРД)"

    def run(self, file_path, progress_bar=None):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                sentences = [line.strip() for line in f if line.strip()]
            if not sentences: return ["(ПРД)"] * len(sentences), ["(ПРД)"] * len(sentences)

            pure_parses, full_parses = [], []
            self.stats['start_time'] = time.time()

            if progress_bar is None:
                desc_str = "GPU Parsing" if self.use_gpu else "CPU Parsing"
                progress_bar = tqdm(total=len(sentences), desc=desc_str, unit="sent", ncols=100, position=0, leave=False)

            for i, sentence in enumerate(sentences):
                self.stats['total_processed'] += 1
                pure_parse, full_parse = self.process_single_sentence(sentence, i+1)
                pure_parses.append(pure_parse)
                full_parses.append(full_parse)
                if pure_parse != "(ПРД)": self.stats['successful_parses'] += 1
                else: self.stats['failed_parses'] += 1
                progress_bar.update(1)

            progress_bar.close()
            return pure_parses, full_parses
        except Exception as e:
            if progress_bar: progress_bar.close()
            return ["(ПРД)"] * len(sentences), ["(ПРД)"] * len(sentences)

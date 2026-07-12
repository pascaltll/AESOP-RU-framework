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

# --- FUNCIONES DE MANIPULACIÓN DE ÁRBOLES ---
def deleaf(parse_string):
    """Elimina las hojas de un árbol de parseo de NLTK."""
    tree = Tree.fromstring(parse_string.strip(), read_leaf=lambda s: "")
    for sub in tree.subtrees():
        new_children = [child for child in sub
                       if not isinstance(child, str) and
                       len(list(child.subtrees(filter=lambda x: x.label() == '-NONE-'))) != len(child.leaves())]
        sub.clear()
        sub.extend(new_children)
    oneline = tree.pformat(margin=10000, parens=[" ( ", " ) "])
    return re.sub(r'\s+', ' ', oneline).strip()

def trim_tree_nltk(root, height):
    try:
        root.label()
    except AttributeError:
        return
    if height < 1:
        return
    all_child_state = []
    all_child_state.append(root.label())
    if len(root) >= 1:
        for child in root:
            result = trim_tree_nltk(child, height - 1)
            if result:
                all_child_state.append(result)
    return all_child_state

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

def map_to_ptb_label(label):
    """Mapea etiquetas personalizadas de constituency-from-dependency a etiquetas PTB."""
    label_map = {
        "sentence": "ROOT",
        "core": "S",  # Frase principal
        "predicate": "VP",  # Predicado verbal
        "object": "NP",  # Objeto nominal
        "subject": "NP",  # Sujeto nominal
        "subordinative": "SBAR",  # Subordinada (e.g., cláusulas subordinadas)
        "subordinative-conjunction": "IN",  # Conjunciones subordinadas
        "compound-predicate": "VP",  # Predicado compuesto
        "coordinative-conjunction": "CC",  # Conjunciones coordinadas
        "definition": "NP",  # Definición o complemento nominal
        "restrictive-particle": "RB",  # Partícula restrictiva (adverbio)
        "endpunct": ".",  # Puntuación final
    }
    return label_map.get(label.upper(), label.upper())  # Default to uppercase if unmapped


def constituency_dict_to_ptb(tree_dict, level=0):
    """
    Convierte el diccionario de constituyentes a formato Penn Treebank (paréntesis)
    con etiquetas en mayúsculas y mapeo a PTB.
    """
    if "text" in tree_dict:
        return f"({map_to_ptb_label(tree_dict['type'])} {tree_dict['text']})"
    children_ptb = []
    for key in sorted(tree_dict.keys()):
        if key != "type":
            child_ptb = constituency_dict_to_ptb(tree_dict[key], level + 1)
            children_ptb.append(child_ptb)
    return f"({map_to_ptb_label(tree_dict['type'])} {' '.join(children_ptb)})" if children_ptb else f"({map_to_ptb_label(tree_dict['type'])})"

class russian_parsetree_extractor:
    def __init__(self):
        pass

    def run(self, file):
        print(f"Parsing file: {file}")
        try:
            with open(file, "r", encoding="utf-8") as f:
                sentences = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            print(f"Error: Archivo no encontrado: {file}")
            return [], []
        pure_parses = []
        full_parses = []
        for sentence in sentences:
            try:
                ds_json = spacy_json(sentence)
                dependency_tree = json_to_dependency_tree(ds_json)
                constituency_tree_dict = dependency_tree_to_constituency_tree(dependency_tree)
                formatted_tree = format_constituency_tree(constituency_tree_dict)
                ptb_string = constituency_dict_to_ptb(formatted_tree)  # Use updated function
                full_parses.append(ptb_string)
                pure_parse = deleaf(ptb_string)
                pure_parses.append(pure_parse)
            except Exception as e:
                print(f"Error parsing sentence '{sentence}': {e}")
                pure_parses.append("()")
                full_parses.append("()")
        return pure_parses, full_parses
    
    def cleanup(self):
        pass


# --- FUNCIONES AUXILIARES Y ROUGE ---
def remove_leaves_from_tree(root):
    try:
        root.label()
    except AttributeError:
        return
    all_child_state = [[root.label()]]
    for child in root:
        result = remove_leaves_from_tree(child)
        if result:
            all_child_state.append(result)
    return all_child_state

def clean_tuple_str(tuple_str):
    new_str_ls = []
    if len(tuple_str) == 1:
        new_str_ls.append(tuple_str[0])
    else:
        for i in str(tuple_str).split(", "):
            if i.count("'") == 2:
                new_str_ls.append(i.replace("'", ""))
            elif i.count("'") == 1:
                new_str_ls.append(i.replace("\"", ""))
    return ' '.join(new_str_ls)

def prune_tree(parse_string, height):
    parse_tree = Tree.fromstring(parse_string)
    non_leaf_tree = remove_leaves_from_tree(parse_tree)
    return clean_tuple_str(to_tuple(trim_tree(non_leaf_tree, height)))

def rouge_score(string, ls):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_result = [scorer.score(string, ls[i]) for i in range(len(ls))]
    return [i["rouge1"].fmeasure for i in rouge_result], [i["rouge2"].fmeasure for i in rouge_result], [i["rougeL"].fmeasure for i in rouge_result]

def trim_tree(root, height):
    if isinstance(root, str):
        return root
    if height < 1:
        return
    all_child_state = root[0] if root else []
    for child in root[1:] if len(root) > 1 else []:
        result = trim_tree(child, height - 1)
        if result:
            all_child_state.append(result)
    return all_child_state

def string_comma(string):
    start = 0
    new_string = ''
    while start < len(string):
        if string[start:].find(",") == -1:
            new_string += string[start:]
            break
        index = string[start:].find(",")
        if start + index - 2 >= 0 and string[start + index - 2] != "(":
            new_string += string[start:start + index] + " "
        else:
            new_string = new_string[:start] + ", "
        start += index + 1
    return new_string.strip()

def to_tuple(lst):
    return tuple(to_tuple(i) if isinstance(i, list) else i for i in lst)

def trim_str(string, height):
    return clean_tuple_str(to_tuple(trim_tree_nltk(Tree.fromstring(string), height)))

def generate_dict(lines):
    result = {}
    for line in lines:
        line = line.strip("\n").split("\t")
        if len(line) < 2: continue
        try:
            tuple_str = ast.literal_eval(line[0])
            count = int(line[1])
        except (ValueError, SyntaxError):
            continue
        if tuple_str[0] in result:
            result[tuple_str[0]].append(tuple_str[1])
        else:
            result[tuple_str[0]] = [tuple_str[1]]
        if tuple_str[1] in result:
            result[tuple_str[1]].append(tuple_str[0])
        else:
            result[tuple_str[1]] = [tuple_str[0]]
    return result

def generate_counts_dict(lines):
    result = {}
    for line in lines:
        line = line.strip("\n").split("\t")
        if len(line) < 2: continue
        try:
            tuple_str = ast.literal_eval(line[0])
            count = int(line[1])
        except (ValueError, SyntaxError):
            continue
        if tuple_str[0] in result:
            result[tuple_str[0]].append(count)
        else:
            result[tuple_str[0]] = [count]
        if tuple_str[1] in result:
            result[tuple_str[1]].append(count)
        else:
            result[tuple_str[1]] = [count]
    return result

def pick_n_parses_freqs(level, freq, res1, n):
    all_parses = list(level.keys())
    return_result = []
    for i in res1:
        candidate_ls = level[all_parses[i]]
        freq_ls = freq[all_parses[i]]
        if sum(freq_ls) == 0:
            prob_ls = [1 / len(freq_ls)] if freq_ls else []
        else:
            prob_ls = [item / sum(freq_ls) for item in freq_ls]
        if not prob_ls: continue
        if n < len(candidate_ls):
            return_result.append(choice(candidate_ls, n, replace=False, p=prob_ls).tolist())
        else:
            return_result.append(candidate_ls)
    return list(itertools.chain.from_iterable(return_result))

def step2_rouge(level, freq, src_str, level_n, k_picks=5, n=2):
    all_parses = list(level.keys())
    rouge1, rouge2, rougeL = rouge_score(src_str, all_parses)
    res1_before_pick = sorted(range(len(rouge1)), key=lambda sub: rouge1[sub])
    res2_before_pick = sorted(range(len(rouge2)), key=lambda sub: rouge2[sub])
    resL_before_pick = sorted(range(len(rougeL)), key=lambda sub: rougeL[sub])
    res1, res2, resL = res1_before_pick[-k_picks:], res2_before_pick[-k_picks:], resL_before_pick[-k_picks:]
    w1, w2, w3 = 0.2, 0.3, 0.5
    weighted_res = [w1 * x + w2 * y + w3 * z for x, y, z in zip(rouge1, rouge2, rougeL)]
    resW = sorted(range(len(weighted_res)), key=lambda sub: weighted_res[sub])[-k_picks:]
    print("start parsing rouge 1")
    parses_1 = pick_n_parses_freqs(level, freq, res1, n)
    print("start parsing rouge 2")
    parses_2 = pick_n_parses_freqs(level, freq, res2, n)
    print("start parsing rouge L")
    parses_L = pick_n_parses_freqs(level, freq, resL, n)
    print("start parsing rouge weighted")
    parses_weighted = pick_n_parses_freqs(level, freq, resW, n)
    return parses_1, parses_2, parses_L, parses_weighted

def pick_n_parses_freqs_new(level, freq, res1, n):
    all_parses = list(level.keys())
    return_result = []
    for i in res1:
        candidate_ls = level[all_parses[i]]
        freq_ls = freq[all_parses[i]]
        if freq_ls:
            max_freq_index = freq_ls.index(max(freq_ls))
            return_result.append([candidate_ls[max_freq_index]])
    return list(itertools.chain.from_iterable(return_result))

def step2_rouge_new(level, freq, src_str, level_n, k_picks=10, n=1):
    all_parses = list(level.keys())
    rouge1, rouge2, rougeL = rouge_score(src_str, all_parses)
    res1_before_pick = sorted(range(len(rouge1)), key=lambda sub: rouge1[sub])
    res2_before_pick = sorted(range(len(rouge2)), key=lambda sub: rouge2[sub])
    resL_before_pick = sorted(range(len(rougeL)), key=lambda sub: rougeL[sub])
    res1, res2, resL = res1_before_pick[-k_picks:], res2_before_pick[-k_picks:], resL_before_pick[-k_picks:]
    w1, w2, w3 = 0.2, 0.3, 0.5
    weighted_res = [w1 * x + w2 * y + w3 * z for x, y, z in zip(rouge1, rouge2, rougeL)]
    resW = sorted(range(len(weighted_res)), key=lambda sub: weighted_res[sub])[-k_picks:]
    print("start parsing rouge 1")
    parses_1 = pick_n_parses_freqs_new(level, freq, res1, n)
    print("start parsing rouge 2")
    parses_2 = pick_n_parses_freqs_new(level, freq, res2, n)
    print("start parsing rouge L")
    parses_L = pick_n_parses_freqs_new(level, freq, resL, n)
    print("start parsing rouge weighted")
    parses_weighted = pick_n_parses_freqs_new(level, freq, resW, n)
    return parses_1, parses_2, parses_L, parses_weighted

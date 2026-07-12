"""
ru_tree_parser.py
Parser de árboles PS para ruso, in-distribution con el entrenamiento de AESOP-RU.

Replica exactamente el pipeline de Mi_procesamiento_datos_RU.ipynb:
  SpaCy (ru_core_news_lg) → DS JSON → constituency_tree_builder → etiquetas rusas

NO modifica helper/utils.py original. Se usa desde pipeline_auditoria_v3.py
importando russian_tree_parser en lugar de russian_parsetree_extractor.
"""

import os
import sys
import re
import logging
import time
from copy import deepcopy

import torch
from tqdm import tqdm

# ── Paths hacia constituency-from-dependency ──────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CONST_DEP_PATH = os.path.join(_THIS_DIR, "constituency-from-dependency")
if _CONST_DEP_PATH not in sys.path:
    sys.path.insert(0, _CONST_DEP_PATH)

try:
    from constituency_tree_builder.creator import dependency_tree_to_constituency_tree
    from constituency_tree_builder.utils import json_to_dependency_tree
except ImportError as e:
    raise ImportError(
        f"No se pudo importar constituency_tree_builder: {e}\n"
        f"Verifica que constituency-from-dependency esté en: {_CONST_DEP_PATH}"
    )

# ── Mapa de etiquetas — confirmado en Mi_procesamiento_datos_RU.ipynb ─────────
EN_TO_RU_LABELS = {
    'root':                         'ПРД',
    'sentence':                     'ПРД',
    'core':                         'ОСН',
    'subject':                      'ПОД',
    'predicate':                    'СКЗ',
    'object':                       'ДОП',
    'indirect-object':              'ДОП',
    'direct-object':                'ДОП',
    'adverbial':                    'ОБСТ',
    'definition':                   'ОПР',
    'np':                           'СГ',
    'vp':                           'ГГ',
    'pp':                           'ПГ',
    'adjp':                         'ПРГ',
    'advp':                         'НГ',
    'compound-sentence':            'СП',
    'adversative-conjunction':      'ПС',
    'coordinative-conjunction':     'СС',
    'preposition':                  'ПРДЛ',
    'endpunct':                     'ЗП',
    'punctuation':                  'ЗП',
    'punct':                        'ЗП',   # ← nuevo
    'subordinative':                'П-ПРД',
    'introduction':                 'ВВ',
    'introduction-sentence':        'ВВ-ПРД',
    'direct-speech':                'П-РЕЧЬ',
    'compound-predicate':           'С-СКЗ',
    'main-verb':                    'ОСН-ГЛ',
    'aux-verb':                     'ВС-ГЛ',
    'comparative-clause':           'СР-ПРД',
    'comparative-conjunction':      'СР-СОЮЗ',
    'homogeneous-subjects':         'О-ПОД',
    'homogeneous-predicates':       'О-СКЗ',
    'homogeneous-objects':          'О-ДОП',
    'homogeneous-adverbials':       'О-ОБСТ',
    'homogeneous-main-nominatives': 'О-ПОД',  # ← nuevo: nominativos homogéneos → О-ПОД
    'restrictive-particle':         'ОТР-ЧСТ',
    'particle':                     'ЧСТ',    # ← nuevo
    'unk':                          'НЕИЗВ',
}

def _label_to_ru(label: str) -> str:
    return EN_TO_RU_LABELS.get(label.lower(), label.upper())


# ── Helpers de árbol ─────────────────────────────────────────────────────────

def _format_constituency_tree(ctree):
    """Normaliza el dict de constituyentes (_type/_token → type/text)."""
    ctree = deepcopy(ctree)
    nodes = [ctree]
    while nodes:
        node = nodes.pop()
        for key in list(node.keys()):
            if not key.startswith("_"):
                nodes.append(node[key])
        if "_type" in node:
            node["type"] = node.pop("_type")
        if "_token" in node:
            token = node.pop("_token")
            node["text"] = token["text"]
    return ctree

def _constituency_dict_to_ptb_ru(tree_dict, level=0) -> str:
    """
    Convierte el dict de constituyentes a string PTB con etiquetas rusas.
    Replica constituency_dict_to_ptb del preprocessing pero con EN_TO_RU_LABELS.
    """
    if "text" in tree_dict:
        label = _label_to_ru(tree_dict["type"])
        return f"({label} {tree_dict['text']})"
    children = []
    for key in sorted(tree_dict.keys()):
        if key != "type":
            children.append(_constituency_dict_to_ptb_ru(tree_dict[key], level + 1))
    label = _label_to_ru(tree_dict["type"])
    if children:
        return f"({label} {' '.join(children)})"
    return f"({label})"

def _wrap_root(tree_str: str) -> str:
    """Si la raíz es ОСН en lugar de ПРД, la envuelve correctamente."""
    tree_str = tree_str.strip()
    if tree_str.startswith("(ОСН"):
        return f"(ПРД {tree_str} (ЗП .))"
    return tree_str


# ── SpaCy → DS JSON ──────────────────────────────────────────────────────────

_spacy_model = None

def _get_spacy_model():
    """Carga ru_core_news_lg una sola vez (igual que en el preprocessing)."""
    global _spacy_model
    if _spacy_model is None:
        try:
            import ru_core_news_lg
            _spacy_model = ru_core_news_lg.load()
            logging.info("✅ SpaCy ru_core_news_lg cargado.")
        except Exception as e:
            raise ImportError(
                f"No se pudo cargar ru_core_news_lg: {e}\n"
                "Instala con: pip install ru_core_news_lg"
            )
    return _spacy_model

def _spacy_json(sentence: str) -> list:
    """
    Convierte una oración a JSON de dependencias usando SpaCy.
    Réplica exacta de la función spacy_json del preprocessing.
    """
    model = _get_spacy_model()
    doc = model(sentence)
    return [
        {
            "id":      word.i,
            "text":    word.text,
            "lemma":   word.lemma_,
            "pos":     word.pos_.upper(),
            "head_id": word.head.i,
            "deprel":  word.dep_.lower(),
        }
        for word in doc
    ]


# ── Parser principal ─────────────────────────────────────────────────────────

class RussianTreeParser:
    """
    Parser de constituyentes para ruso, in-distribution con AESOP-RU.

    Pipeline: SpaCy (ru_core_news_lg) → DS JSON → constituency_tree_builder
              → etiquetas rusas (EN_TO_RU_LABELS) → string PTB

    Reemplaza russian_parsetree_extractor sin modificar el código original.
    Interfaz compatible: parser.parse_sentence(text) → (pure_parse, full_parse)
    """

    FALLBACK = "(ПРД)"

    def __init__(self):
        # Precarga SpaCy al instanciar
        _get_spacy_model()
        logging.info("✅ RussianTreeParser listo (SpaCy ru_core_news_lg).")

    def parse_sentence(self, sentence: str) -> tuple[str, str]:
        """
        Parsea una oración y devuelve (pure_parse, full_parse).
        pure_parse = árbol sin hojas  [no se usa en auditoría]
        full_parse = árbol completo CON hojas  ← lo que necesita AESOP
        """
        try:
            sentence = sentence.strip()
            if not sentence:
                return self.FALLBACK, self.FALLBACK
            if len(sentence.split()) > 100:
                sentence = " ".join(sentence.split()[:50])

            ds_json          = _spacy_json(sentence)

            if not ds_json:
                logging.warning(f"SpaCy devolvió JSON vacío para: '{sentence[:50]}'")
                return self.FALLBACK, self.FALLBACK

            dep_tree         = json_to_dependency_tree(ds_json)
            const_tree_dict  = dependency_tree_to_constituency_tree(dep_tree)
            formatted        = _format_constituency_tree(const_tree_dict)
            full_parse       = _constituency_dict_to_ptb_ru(formatted)
            full_parse       = _wrap_root(full_parse)

            if not full_parse or len(full_parse) < 5:
                logging.warning(f"Parse demasiado corto para: '{sentence[:50]}' → '{full_parse}'")
                return self.FALLBACK, self.FALLBACK

            return self.FALLBACK, full_parse

        except Exception as e:
            logging.warning(f"Error parseando '{sentence[:50]}': {type(e).__name__}: {e}")
            return self.FALLBACK, self.FALLBACK

    def parse_file(self, file_path: str) -> tuple[list, list]:
        """
        Parsea todas las oraciones de un archivo.
        Interfaz compatible con russian_parsetree_extractor.run().
        """
        with open(file_path, "r", encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]

        pure_parses, full_parses = [], []
        for sent in sentences:
            p, f = self.parse_sentence(sent)
            pure_parses.append(p)
            full_parses.append(f)

        return pure_parses, full_parses

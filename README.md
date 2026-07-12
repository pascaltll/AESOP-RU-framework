# AESOP-RU: Syntactically-Controlled Paraphrase Generation for Behavioral Auditing of Russian-Language Transformer Classifiers

[![Paper](https://img.shields.io/badge/Paper-Springer_SCI-blue)](https://doi.org/TBD)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/jtuesta/aesop-ru-corpus)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Overview

AESOP-RU is a framework for probing how Russian-language Transformer classifiers respond to systematic changes in sentence structure. It fine-tunes `ru-BART-large` with a Custom Masked Loss that enforces SynTagRus constituent-tree constraints while allowing controlled masking at varying noise levels η.

**Key findings:**
- 6 out of 7 tested architectures show statistically significant sensitivity to syntactic perturbation (H₁: ΔF₁ ≥ 10%)
- Bidirectional encoders maintain macro-F₁ > 75% even at η = 29% (lexical dominance)
- Causal decoders show higher sensitivity (OPT: ΔF₁ = 25.44%)

## Repository Structure

```
aesop-ru/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
│
├── src/                          # Core framework code
│   ├── __init__.py
│   ├── ds_to_ps.py              # DS→PS tree converter (Algorithm 1)
│   ├── ru_tree_parser.py         # SpaCy-based Russian PS parser
│   ├── masking.py                # Stochastic syntactic masking (Algorithm 2)
│   ├── custom_masked_loss.py     # Custom Masked Loss (L_CE + γ·L_syn)
│   ├── dataloader.py             # DataLoader for ru-BART-large
│   └── utils.py                  # Shared utilities
│
├── experiments/
│   ├── phase1_train_generator.py # Phase 1: Fine-tune ru-BART-large
│   ├── phase2_train_classifiers.py  # Phase 2: Train 7 frozen classifiers
│   ├── phase2_behavioral_audit.py   # Phase 2: Run ΔF₁(η) audit
│   ├── experiment2_template_vs_random.py  # Exp 2: Template vs Random masking
│   └── configs/
│       ├── phase1_config.yaml
│       └── phase2_config.yaml
│
├── data/                         # Processed data (see HuggingFace for full)
│   ├── README.md                 # Data documentation
│   ├── test_clean_g1.txt         # 66 Genre 1 test sentences
│   ├── test_clean_g2.txt         # 71 Genre 2 test sentences
│   └── ud_to_syntagrus.json      # UD → SynTagRus label mapping
│
├── figures/
│   ├── generate_figures_springer_v2.py
│   └── *.eps                     # Generated figures
│
├── paper/
│   ├── author.tex                # Springer SCI camera-ready
│   ├── styles/svproc.cls
│   └── compilar.sh
│
└── results/                      # Experimental results
    ├── phase1_metrics.csv         # BERTScore, chrF++, TED by η
    ├── phase2_audit_results.csv   # macro-F₁ matrix (7 models × 5 η)
    └── experiment2_results.csv    # Template vs Random comparison
```

## Installation

```bash
git clone https://github.com/jtuesta/aesop-ru.git
cd aesop-ru
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.1
- Transformers ≥ 4.36
- Stanza ≥ 1.7.0
- NVIDIA GPU with ≥ 11 GB VRAM (tested on 2× RTX 2080 Ti)

## Quick Start

### 1. Parse Russian text into PS trees

```python
from src.ds_to_ps import ds_to_ps
from src.ru_tree_parser import parse_sentence

# Parse a Russian sentence
tree = parse_sentence("Итак, текст — это продукт письменного варианта языка.")
ps_tree = ds_to_ps(tree)
print(ps_tree)
# (ПРД (ОСН (ВВОДН Итак) (ПОД текст это) (СКЗ продукт) (ДОП (ОПР письменного) варианта языка)))
```

### 2. Apply syntactic masking

```python
from src.masking import mask_tree

masked_tree, visible_positions = mask_tree(ps_tree, eta=0.29)
print(masked_tree)
# ([MASK] ([MASK] (ВВОДН ) ([MASK] ) ([MASK] ) ([MASK] (ОПР ) ([MASK] ) ([MASK] ))))
```

### 3. Generate paraphrases

```python
from experiments.phase2_behavioral_audit import generate_paraphrase

paraphrase = generate_paraphrase(
    sentence="Итак, текст — это продукт письменного варианта языка.",
    eta=0.29,
    checkpoint="results/bart-full_eta29/checkpoint-152730"
)
```

## Reproducing Results

### Phase 1: Train the paraphrase generator

```bash
python experiments/phase1_train_generator.py \
    --config experiments/configs/phase1_config.yaml \
    --gpus 2
```

### Phase 2: Behavioral audit

```bash
# Step 1: Train classifiers on original corpus
python experiments/phase2_train_classifiers.py \
    --config experiments/configs/phase2_config.yaml

# Step 2: Run audit across all η levels
python experiments/phase2_behavioral_audit.py \
    --eta 0 3 5 9 29 \
    --test-sentences data/test_clean_g1.txt data/test_clean_g2.txt
```

## Citation

```bibtex
@inproceedings{TuestaLlaja2026aesopru,
    author    = {Tuesta Llaja, Juan Carlos and Chudova, Natalya V. 
                 and Devyatkin, Dmitry A.},
    title     = {{AESOP-RU}: Syntactically-Controlled Paraphrase Generation
                 for Behavioral Auditing of Russian-Language Transformer
                 Classifiers},
    booktitle = {Neuroinformatics-2026},
    series    = {Studies in Computational Intelligence},
    publisher = {Springer},
    year      = {2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- Corpus provided by V.A. Salimovsky (Perm State University)
- Research conducted at MIPT, Department of Fundamental Methods of AI
- Computational resources: Federal Research Center "Informatics and Control" RAS

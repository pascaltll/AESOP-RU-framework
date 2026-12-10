# AESOP-RU

Syntactically controlled paraphrase generation for behavioral auditing of Russian-language Transformer classifiers.

This repository contains the code, data, and experimental pipeline for the paper accepted at Neuroinformatics-2026 (Springer Studies in Computational Intelligence).

## What this does

AESOP-RU takes a Russian sentence, parses its syntactic structure into a constituent tree (SynTagRus format), then systematically masks portions of that tree at a controlled rate η before generating a paraphrase. By feeding both the original and the perturbed version to a frozen classifier, we can measure whether the classifier's decisions depend on syntax or just on vocabulary.

We tested seven Transformer architectures. Bidirectional encoders (RuBERT, mBERT, DistilmBERT) barely flinched — they kept classifying correctly even when we broke 29% of the syntactic structure. Causal decoders (ruGPT3, OPT) were much more sensitive. This tells us that the encoders are mostly reading lexical cues, not syntactic ones.

## Repository layout

```
src/
├── ds_to_ps/                    # Dependency → Phrase Structure converter
│   ├── main.py                  # Entry point for DS→PS conversion
│   ├── dependency_parsing.py    # Stanza-based dependency parser
│   ├── constituency_tree_builder/  # Tree construction modules
│   ├── resources/               # SynTagRus verbal nouns list
│   └── NOTICE.md                # Origin (GPL-3.0 upstream) and local changes
├── phase1_generator/            # Phase 1: paraphrase generator training
│   ├── train_custom_mask.py     # ru-BART-large fine-tuning with Custom Masked Loss
│   ├── data_processing.py       # Leipzig corpus preprocessing
│   ├── 1_extract_raw_data.py    # CSV → txt extraction
│   ├── helper/                  # Tree manipulation utilities (deleaf, trim)
│   ├── evaluation/              # BERTScore / ROUGE evaluation
│   ├── scripts/                 # Shell launchers for all η levels and seeds
│   └── DATA_PIPELINE.md         # Detailed preprocessing documentation
├── phase2_audit/                # Phase 2: behavioral audit of classifiers
│   ├── pipeline_audit_v5.py     # Main audit pipeline (3 seeds, 5 η levels)
│   ├── train_frozen_classifiers.py  # Train 7 classifiers on original corpus
│   ├── ru_tree_parser.py        # SpaCy-based Russian tree parser
│   ├── helper/                  # Phase 2 utilities
│   └── debug/                   # 15 verification/inspection scripts
├── ted_calculator.py            # Tree Edit Distance computation
├── chrf_calculator.py           # chrF++ metric
└── utils.py                     # Shared utilities

data/
├── raw_corpus/                  # Genre 1 & 2 source texts (Salimovsky, PSNRU)
└── test_sentences/              # 137 deduplicated test sentences (66 G1 + 71 G2)

results/                         # Experimental CSVs (Phase 1 & 2 metrics)
tests/                           # Static checks, import smoke test, generation smoke test
legacy/                          # Old scripts kept for reference (not maintained)
```

Full processed data and model checkpoints are hosted on [HuggingFace](https://huggingface.co/datasets/jctuesta/aesop-ru-data).

## Setup

```bash
git clone https://github.com/pascaltll/AESOP-RU-framework.git
cd AESOP-RU-framework
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download ru_core_news_lg
```

Tested with Python 3.9+, PyTorch 2.1+ (smoke tests re-checked on Python 3.11, CPU), on 2× RTX 2080 Ti (11 GB VRAM each).

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/test_static.py            # fast checks (also run in CI)
pytest tests/test_imports.py           # core modules import (needs the full environment)
RUN_HF_TEST=1 pytest tests/test_generation.py -s   # downloads ~1.5 GB, generates a paraphrase
```

## Running the experiments

**Phase 1** — Train the paraphrase generator:
```bash
cd src/phase1_generator/scripts
bash run_custom_mask_experiments.sh
```
This fine-tunes `sn4kebyt3/ru-bart-large` with the Custom Masked Loss at η ∈ {0%, 3%, 5%, 9%, 29%}, seeds {42, 100, 2026}. See `DATA_PIPELINE.md` for the full preprocessing flow.

**Phase 2** — Audit the classifiers:
```bash
cd src/phase2_audit
python pipeline_audit_v5.py
```
This trains 7 frozen classifiers, generates paraphrases at each η, and computes ΔF₁ across the 137-sentence test pool.

## Data

The corpus comprises two genres of Russian scientific discourse (provided by V.A. Salimovsky, Perm State University):
- **Genre 1** — Description of a new scientific phenomenon (584 sentences, 66 test)
- **Genre 2** — Explication of a scientific concept (358 sentences, 71 test)

The paraphrase generator was trained on a 10% subset of [ru-paraphrase-NMT-Leipzig](https://huggingface.co/datasets/cointegrated/ru-paraphrase-NMT-Leipzig) (81,443 pairs).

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

## Acknowledgments

Corpus materials provided by V.A. Salimovsky (Perm State National Research University). Research conducted at MIPT under supervision of N.V. Chudova and D.A. Devyatkin, with computational resources from the Federal Research Center "Informatics and Control" RAS.

## License

MIT

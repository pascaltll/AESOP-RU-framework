"""Smoke test: load a published checkpoint and run generation with the pipeline's recipe.

This checks that the *mechanics* work (the checkpoint loads, the tokenizer handles the
##SEP## format and the model emits "<tree> ##SEP## <paraphrase>"). It deliberately does NOT
assert paraphrase quality: outputs of the released checkpoints are noisy (dropped letters,
occasional repetition loops), see the README.

Downloads ~1.5 GB from Hugging Face on first run, so it is opt-in:

    RUN_HF_TEST=1 pytest tests/test_generation.py -v -s

Set AESOP_CHECKPOINT to use another folder of the dataset (default: bart-custom_mask_09).
"""
import os
import re

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_HF_TEST") != "1",
    reason="opt-in: set RUN_HF_TEST=1 (downloads ~1.5 GB from Hugging Face)",
)

REPO_ID = "jctuesta/aesop-ru-data"
CHECKPOINT = os.environ.get("AESOP_CHECKPOINT", "bart-custom_mask_09")
SEP = "##SEP##"

# Input format used in training: "<sentence> ##SEP## <constituency tree> ##SEP## <masked tree>"
SOURCE = (
    "Он не вернётся? ##SEP## "
    "(ПРД (ОСН (СКЗ (ОТР-ЧСТ не) (СКЗ вернётся)) (ПОД Он)) (ЗП ?)) ##SEP## "
    "(ПРД (ОСН (СКЗ (ЧСТ) (СКЗ (ОТР-ЧСТ) (СКЗ))) (ПОД)) (ЗП))"
)


def test_checkpoint_generation_runs():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")

    local = hub.snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=[f"checkpoints/{CHECKPOINT}/*"],
        ignore_patterns=["*/evaluation_results/*", "*/training_args.bin"],
    )
    path = os.path.join(local, "checkpoints", CHECKPOINT)

    tok = transformers.AutoTokenizer.from_pretrained(path, use_fast=False)
    tok.src_lang = "ru_RU"
    model = transformers.AutoModelForSeq2SeqLM.from_pretrained(path).eval()

    inputs = tok([SOURCE], return_tensors="pt", truncation=True, max_length=640)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            forced_bos_token_id=tok.lang_code_to_id["ru_RU"],
            max_length=256,
            num_beams=4,
            early_stopping=True,
            repetition_penalty=1.3,
        )
    # Same decoding as pipeline_audit_v5.py: keep special tokens so ##SEP## survives.
    raw = tok.decode(out[0], skip_special_tokens=False)
    for t in ("<s>", "</s>", "<pad>"):
        raw = raw.replace(t, "")
    paraphrase = raw.split(SEP)[-1].strip() if SEP in raw else raw.strip()
    print(f"\nRAW:        {raw}\nPARAPHRASE: {paraphrase}")

    assert SEP in raw, "model did not emit the '<tree> ##SEP## <paraphrase>' format"
    assert re.search(r"[А-Яа-яЁё]{2,}", paraphrase), f"no Russian text after ##SEP##: {paraphrase!r}"

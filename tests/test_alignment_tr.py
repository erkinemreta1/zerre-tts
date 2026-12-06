import json
from pathlib import Path

import numpy as np
import pytest

from zerre.align import ALIGNER_MODEL, ctc_viterbi, label_fallback
from zerre.text import PHONE_SET, UNK, language


def test_ctc_backtrace_reaches_state_148():
    labels = np.ones(74, dtype=np.int64)
    expected = np.arange(2 * len(labels) + 1)
    # Repeated labels need intervening blanks. Alternating blank/label emissions
    # leave exactly one path, including the final blank at extended state 148.
    log_probs = np.full((len(expected), 2), -np.inf)
    log_probs[expected, expected % 2] = 0.0
    np.testing.assert_array_equal(ctc_viterbi(log_probs, labels), expected)


def test_fallback_has_unknown_and_turkish_velar_stop():
    fallback = label_fallback()
    assert fallback[UNK] == "<unk>"
    assert language().code == "tr"
    # the recogniser's eSpeak snapshot writes IPA ɡ (U+0261), eSpeak NG 1.52 writes g
    assert fallback["g"] == "ɡ"


def test_every_inventory_phone_has_a_recogniser_label():
    """Needs the aligner vocabulary in the local HF cache; skipped otherwise."""
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(ALIGNER_MODEL, "vocab.json", local_files_only=True)
    except Exception:  # noqa: BLE001 - cache miss is not a test failure
        pytest.skip("aligner vocabulary is not in the HF cache")
    vocabulary = json.loads(Path(path).read_text(encoding="utf-8"))
    fallback = label_fallback()
    missing = sorted(phone for phone in PHONE_SET if phone not in vocabulary and phone not in fallback)
    assert not missing, f"recogniser cannot label these phones: {missing}"

import os
import subprocess
import sys

import pytest

from zerre import lang, text
from zerre.config import Config


@pytest.fixture
def ku(monkeypatch):
    previous = text.language().code
    monkeypatch.setenv(lang.LANGUAGE_VARIABLE, previous)
    try:
        yield text.set_language("ku")
    finally:
        text.set_language(previous)


def require_espeak():
    try:
        text.espeak_executable()
    except RuntimeError:
        pytest.skip("eSpeak NG is not installed")


def test_registration_and_tokens(ku):
    assert ku is lang.get("ku") and ku.espeak_voice == "ku"
    assert len(set(ku.symbols)) == ku.vocab_size == Config().vocab_size
    assert ku.canonical("ɡ") == ("g",) and ku.aligner_fallback["g"] == "ɡ"
    assert [ku.canonical(p) for p in ("q", "k", "x", "h")] == [("q",), ("k",), ("x",), ("h",)]
    phones = text.tokenize([(False, [[("q", 0), ("ɛ", 1), ("x", 0), ("ʊ", 0)]])])
    assert phones.ids == tuple(ku.symbol_to_id[s] for s in phones.symbols)
    assert phones.unknown == ()


def test_normalization_uses_the_kurmanji_cardinals(ku):
    assert text.normalize_text("Šev & roj: 4, 21, 105, 2026.") == "Şev û roj: çar, bîst û yek, sed û pênc, du hezar û bîst û şeş."
    assert text.normalize_text("0 001 8 14") == "sifir sifir sifir yek heşt çardeh"
    formatted = "14:30 3,14 1.000 02/12/2026 5-7 %25 9yê 1000000"
    assert text.normalize_text(formatted) == formatted


def test_contrasts_reach_phoneme_ids_through_espeak(ku):
    require_espeak()
    words = "qa ka xa ha şev çav winda ber bêr bir bîr bur bûr"
    actual = text.phonemize(words)
    assert not actual.unknown
    expected = [
        ("q", "a"), ("k", "a"), ("x", "a"), ("h", "a"), ("ʃ", "ɛ", "v"),
        ("tʃ", "a", "v"), ("w", "ɪ", "n", "d", "a"), ("b", "ɛ", "r"),
        ("b", "e", "r"), ("b", "ɪ", "r"), ("b", "i", "r"), ("b", "ʊ", "r"), ("b", "u", "r"),
    ]
    assert " ".join(actual.symbols[1:-1]).split(" <sp> ") == [" ".join(phones) for phones in expected]
    assert text.phonemize("4 û 8").ids == text.phonemize("çar û heşt").ids


def test_distinct_ku_and_tr_frontends_can_be_reselected(ku):
    fingerprint = text.frontend_fingerprint()
    text.set_language("tr")
    assert text.frontend_fingerprint() != fingerprint and text.canonical("x") == ("h",)
    text.set_language("ku")
    assert text.frontend_fingerprint() == fingerprint and text.canonical("x") == ("x",)


def test_language_environment_selects_pack_before_import():
    check = "from zerre import lang, text; from zerre.config import Config; assert lang.current_code() == text.language().code == Config().language == 'ku'"
    subprocess.run([sys.executable, "-c", check], check=True, env={**os.environ, "ZERRE_LANG": "ku"})


def test_alignment_and_cache_follow_runtime_pack(ku, tmp_path):
    import json
    import numpy as np

    text.set_language("tr")
    from zerre import align, annotate, refine
    text.set_language("ku")
    symbols = ["<bos>", "q", "ɛ", "x", "<eos>"]
    cache = tmp_path / "phonemes.jsonl"
    key = annotate.text_key("test")
    cache.write_text(json.dumps({"text_hash": key, "symbols": symbols, "stress": [0]*5, "unknown": []}) + "\n")
    recovered = annotate.phonemize_texts([], cache)[key]
    assert recovered.ids == tuple(ku.symbol_to_id[s] for s in symbols)
    spans = [(0, 0), (2, 2), (5, 5)]
    durations = align.assemble(symbols, spans, 18, np.zeros(18, bool), 256, 24000, align.AlignmentSettings())
    assert all(durations[1:4] > 0) and durations.sum() == 18
    assert len(annotate.boundary_offsets(symbols, durations, np.zeros(18, bool))["vowel_to_voiceless"]) == 1
    assert refine.symbol_class("x") == ku.phones.index("x")
    assert refine.FrameClassifier(80, 1, channels=8).output.out_channels == len(ku.phones) + 2


def test_inference_cli_loads_single_voice_ku_checkpoint(ku, tmp_path, monkeypatch):
    import soundfile as sf
    import torch
    from zerre import infer
    from zerre.config import CHECKPOINT_FORMAT
    from zerre.model import TinyVoca

    require_espeak()
    config = Config(language="ku", speakers=("KM01",), channels=16, heads=2, feedforward=32,
                    predictor_channels=16, encoder_layers=1, acoustic_layers=1, prosody_layers=1)
    checkpoint = tmp_path / "untrained.pt"
    torch.save({"format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "model": TinyVoca(config).state_dict(),
                "frontend": {**text.frontend_identity(), "fingerprint": text.frontend_fingerprint()}}, checkpoint)
    text.set_language("tr")
    with pytest.raises(ValueError, match="token inventory"):
        infer.load_model(checkpoint, check_frontend=False)
    monkeypatch.delenv("ZERRE_LANG")
    output = tmp_path / "test.wav"
    monkeypatch.setattr(sys, "argv", ["infer", "--checkpoint", str(checkpoint), "--text", "Qa.", "--voice", "SES-A",
                                     "--output", str(output)])
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        infer.main()
    finally:
        torch.set_num_threads(previous)
    wave, rate = sf.read(output)
    assert rate == 24000 and len(wave) > 0 and text.language().code == "ku"

import json
import sys

import pytest
import torch

from zerre import lang, train
from zerre.config import CHECKPOINT_FORMAT, Config
from zerre.model import TinyVoca
from zerre.text import fingerprint_identity, frontend_fingerprint
from zerre.warmstart import warm_start_generator


def small_config(language, speakers):
    return Config(language=language, speakers=speakers, channels=16, feedforward=32, predictor_channels=8,
                  encoder_layers=1, prosody_layers=1, acoustic_layers=1)


def training_checkpoint(model):
    return {"format_version": CHECKPOINT_FORMAT, "config": model.config.to_dict(), "step": 18000,
            "frontend": frontend_fingerprint(lang.get(model.config.language)),
            "system": {**{"model." + k: v for k, v in model.state_dict().items()}, "mel_head.bias": torch.ones(80)}}


@pytest.mark.parametrize("source_type", ["training", "export"])
def test_turkish_warm_start_remaps_tokens_and_preserves_target_voice(tmp_path, source_type):
    tr, ku = lang.get("tr"), lang.get("ku")
    source = TinyVoca(small_config("tr", ("MK", "NK")))
    target = TinyVoca(small_config("ku", ("KM01",)))
    fresh = {k: v.clone() for k, v in target.state_dict().items()}
    if source_type == "export":
        path = tmp_path / "inference.pt"
        train.export_model(source, path, 18000)
        checkpoint = torch.load(path, weights_only=True)
        # The exported symbol table is authoritative, including its ordering.
        identity = {k: v for k, v in checkpoint["frontend"].items() if k != "fingerprint"}
        identity["symbols"] = list(tr.symbols[:1] + tr.symbols[:0:-1])
        checkpoint["frontend"] = {**identity, "fingerprint": fingerprint_identity(identity)}
        checkpoint["model"]["tokens.weight"] = torch.cat((source.tokens.weight[:1], source.tokens.weight[1:].flip(0)))
    else:
        checkpoint = training_checkpoint(source)

    report = warm_start_generator(target, checkpoint)
    assert report["source_step"] == 18000
    assert report["shared_symbols"] == len(set(ku.symbols) & set(tr.symbols))
    assert {"q", "x"} <= set(report["new_symbols"])
    source_state = source.state_dict()
    for name, actual in target.state_dict().items():
        if name in ("voices.weight", "frame_voices.weight"):
            torch.testing.assert_close(actual, fresh[name], rtol=0, atol=0)
        elif name == "tokens.weight":
            for symbol, i in ku.symbol_to_id.items():
                expected = source.tokens.weight[tr.symbol_to_id[symbol]] if symbol in tr.symbol_to_id else fresh[name][i]
                torch.testing.assert_close(actual[i], expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, source_state[name], rtol=0, atol=0)
    assert target.phone_tokens.nonzero().flatten().tolist() == sorted(ku.phone_ids)
    assert target.vowel_tokens.nonzero().flatten().tolist() == sorted(ku.symbol_to_id[s] for s in ku.vowels)
    target_path = tmp_path / "target.pt"
    train.export_model(target, target_path, 0)
    exported = torch.load(target_path, weights_only=True)
    assert exported["frontend"]["symbols"] == list(ku.symbols)
    assert exported["frontend"]["fingerprint"] == frontend_fingerprint(ku)


def test_warm_start_rejects_unverifiable_or_incompatible_weights_before_loading():
    source = TinyVoca(small_config("tr", ("MK", "NK")))
    target = TinyVoca(small_config("ku", ("KM01",)))
    fresh_tokens = target.tokens.weight.detach().clone()
    checkpoint = training_checkpoint(source)
    checkpoint["frontend"] = "another version"
    with pytest.raises(ValueError, match="verify"):
        warm_start_generator(target, checkpoint)
    checkpoint = training_checkpoint(source)
    checkpoint["config"]["heads"] = 2
    with pytest.raises(ValueError, match="heads"):
        warm_start_generator(target, checkpoint)
    checkpoint = training_checkpoint(source)
    checkpoint["system"]["model.vocoder.noise.bias"] = torch.zeros(1)
    with pytest.raises(ValueError, match="vocoder.noise.bias"):
        warm_start_generator(target, checkpoint)
    assert torch.equal(target.tokens.weight, fresh_tokens)


def test_warm_start_cli_starts_at_zero_and_resumes(tmp_path, monkeypatch):
    # Stop at the first batch request: exercise both real checkpoint paths without an optimizer step.
    class AtFirstBatch(Exception):
        pass

    def stop_before_batch(self):
        raise AtFirstBatch

    monkeypatch.setattr(train.BucketSampler, "next", stop_before_batch)
    monkeypatch.setattr(train, "Discriminators", lambda: torch.nn.Linear(1, 1))
    source = TinyVoca(small_config("tr", ("MK", "NK")))
    source_path = tmp_path / "turkish.pt"
    torch.save(training_checkpoint(source), source_path)
    target = small_config("ku", ("KM01",))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(target.to_dict()), encoding="utf-8")
    (tmp_path / "annotations.json").write_text(json.dumps({"complete": True, "fingerprint": "target",
                                                           "acoustic_root": str(tmp_path)}))
    token = lang.get("ku").symbol_to_id["q"]
    for name in ("train", "validation"):
        row = {"id": name, "text_hash": name, "speaker": "KM01", "annotation": "target",
               "tokens": [token], "durations": [5], "stress": [0], "frames": 5,
               "frontend": frontend_fingerprint(lang.get("ku")), "acoustic": target.acoustic_fingerprint}
        (tmp_path / (name + ".jsonl")).write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "run"
    args = ["zerre-train", "--train", str(tmp_path / "train.jsonl"), "--validation", str(tmp_path / "validation.jsonl"),
            "--output", str(out), "--config", str(config_path), "--no-preload", "--gan-start", "0", "--device", "cpu"]
    previous = lang.current_code()
    monkeypatch.setenv(lang.LANGUAGE_VARIABLE, previous)
    try:
        monkeypatch.setattr(sys, "argv", [*args, "--warm-start", str(source_path)])
        with pytest.raises(AtFirstBatch):
            train.main()
        checkpoint_path = out / "step-00000000.pt"
        started = torch.load(checkpoint_path, weights_only=True)
        assert started["step"] == 0
        assert started["recipe"]["warm_start"]["source_step"] == 18000
        assert started["optimizer"]["state"] == started["critic_optimizer"]["state"] == {}
        assert started["config"]["speakers"] == ("KM01",)
        lang.set_language(previous)
        monkeypatch.setattr(sys, "argv", [*args, "--resume", str(checkpoint_path)])
        with pytest.raises(AtFirstBatch):
            train.main()
    finally:
        lang.set_language(previous)

"""Initialize a fresh generator from a phoneme checkpoint in another language."""

import torch

from . import lang
from .config import CHECKPOINT_FORMAT
from .lang.base import PAD
from .text import fingerprint_identity, frontend_fingerprint


def warm_start_generator(model, checkpoint):
    """Copy shared generator weights and token rows, keeping both target voice tables."""
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("warm-start requires a language-pack checkpoint")
    source_config = checkpoint["config"]
    source_language = source_config.get("language")
    if not source_language:
        raise ValueError("warm-start checkpoint does not identify its language")

    if "model" in checkpoint:
        source = checkpoint["model"]
        frontend = checkpoint["frontend"]
        if frontend.get("language") != source_language:
            raise ValueError("warm-start source configuration and exported front end disagree")
        identity = {k: v for k, v in frontend.items() if k != "fingerprint"}
        if fingerprint_identity(identity) != frontend.get("fingerprint"):
            raise ValueError("warm-start source front-end fingerprint does not match its exported inventory")
        symbols = frontend["symbols"]
    elif "system" in checkpoint:
        # Training checkpoints store the front-end fingerprint, not the symbol list.
        # A different revision of the source pack could assign the same IDs differently.
        pack = lang.get(source_language)
        if frontend_fingerprint(pack) != checkpoint["frontend"]:
            raise ValueError("cannot verify the training checkpoint's source inventory; use its inference.pt export")
        symbols = pack.symbols
        source = {name.removeprefix("model."): value for name, value in checkpoint["system"].items()
                  if name.startswith("model.")}
    else:
        raise ValueError("warm-start expected a generator export or a training checkpoint")

    if (not isinstance(symbols, (tuple, list)) or not symbols or symbols[0] != PAD
            or any(not isinstance(symbol, str) or not symbol for symbol in symbols)
            or len(set(symbols)) != len(symbols) or len(symbols) != source_config["vocab_size"]):
        raise ValueError("invalid warm-start source symbol inventory")

    # These settings change how weights are interpreted even when tensor shapes match.
    for field in ("sample_rate", "hop", "heads", "synth_fft", "synth_hop", "noise_fft", "noise_hop",
                  "cep_causal", "cep_anti", "noise_cep"):
        if source_config[field] != getattr(model.config, field):
            raise ValueError(f"incompatible warm-start configuration: {field}")

    state = model.state_dict()
    if source.keys() != state.keys():
        missing = sorted(state.keys() - source.keys())
        extra = sorted(source.keys() - state.keys())
        raise ValueError(f"incompatible generator keys: missing={missing}, unexpected={extra}")
    source_voices = source_config["speakers"]
    if not isinstance(source_voices, (tuple, list)) or not source_voices:
        raise ValueError("invalid warm-start source speaker table")
    voice_keys = {"voices.weight", "frame_voices.weight"}
    for name, target in state.items():
        expected = target.shape
        if name == "tokens.weight":
            expected = (len(symbols), model.config.channels)
        elif name in voice_keys:
            expected = (len(source_voices), model.config.channels)
        weight = source[name]
        if not isinstance(weight, torch.Tensor) or weight.shape != expected or not weight.is_floating_point():
            raise ValueError(f"incompatible warm-start tensor {name}; expected floating-point weights of shape {tuple(expected)}")
        if name != "tokens.weight" and name not in voice_keys:
            state[name] = weight

    source_ids = {symbol: index for index, symbol in enumerate(symbols)}
    target_ids = lang.get(model.config.language).symbol_to_id
    shared = [symbol for symbol in target_ids if symbol in source_ids]
    # Clone the fresh embedding: target-only rows keep the normal initialization.
    tokens = state["tokens.weight"].clone()
    source_rows = [source_ids[symbol] for symbol in shared]
    target_rows = [target_ids[symbol] for symbol in shared]
    tokens[target_rows] = source["tokens.weight"][source_rows].to(tokens)
    state["tokens.weight"] = tokens
    model.load_state_dict(state, strict=True)
    return {"source_language": source_language, "source_step": checkpoint.get("step"),
            "shared_symbols": len(shared), "new_symbols": [s for s in target_ids if s not in source_ids]}

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from zerre import lang
from zerre.config import Config
from zerre.data import AnnotatedDataset
from zerre.text import frontend_fingerprint


@pytest.fixture
def importer(monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("soxr")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_kurmanji import import_manifest
    return import_manifest


def manifest(root, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = root / "manifest.tsv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def recording(root, identifier, text, frequency, speaker="reader", split=""):
    rate = 16000
    signal = 0.3 * np.sin(np.arange(rate) * 2 * np.pi * frequency / rate)
    name = f"{identifier}.wav"
    sf.write(root / name, np.column_stack((signal, signal)), rate)
    return {"id": identifier, "speaker_id": speaker, "audio": name, "kurdish": text, "split": split,
            "audio_sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            "source_url": "https://example.org/corpus", "source_license": "CC BY 4.0"}


def test_holds_out_official_text_and_requires_one_speaker(tmp_path, importer):
    import pyarrow.parquet as pq

    rows = [recording(tmp_path, "a", "Navê min Gul e!", 120, split="train"),
            recording(tmp_path, "b", "Navê   min Gul e.", 150, split="dev"),
            recording(tmp_path, "c", "Silav!", 170, split="train"),
            recording(tmp_path, "d", "Ew hat.", 190, speaker="guest"),
            recording(tmp_path, "e", "NAVÊ MIN GUL E", 240)]
    path = manifest(tmp_path, rows)
    output = tmp_path / "parquet"
    with pytest.raises(ValueError, match="select --speaker-id"):
        importer([path], output)
    assert not output.exists()
    info = importer([path], output, "reader")
    assert info["rejected"] == {"overlap with official split": 2}
    assert info["splits"]["train"] == {"clips": 1, "seconds": 1}
    validation = pq.read_table(output / "validation.parquet").to_pylist()
    assert len(validation) == 1
    row = validation[0]
    assert (row["split"], row["source_id"], row["source_speaker_id"], row["voice_id"]) == ("validation", "b", "reader", "KM01")
    decoded, rate = sf.read(io.BytesIO(row["audio"]["bytes"]))
    assert rate == 24000 and decoded.shape == (rate,)
    assert pq.read_table(output / "test.parquet").num_rows == 0


def test_split_is_order_independent_and_detects_duplicate_audio(tmp_path, importer):
    import pyarrow.parquet as pq

    rows = [recording(tmp_path, "a", "Êvar baş!", 180),
            recording(tmp_path, "b", "Êvar baş.", 240),
            recording(tmp_path, "c", "Şev baş!", 140)]
    duplicate = {**rows[0], "id": "z-copy"}
    wrong = {**rows[2], "id": "z-wrong", "kurdish": "Silav!"}
    rows.extend([duplicate, wrong])
    orders = []
    for number, order in enumerate((rows, list(reversed(rows)))):
        output = tmp_path / f"out-{number}"
        info = importer([manifest(tmp_path, order)], output)
        assert info["rejected"] == {"duplicate audio": 1, "identical audio with conflicting transcripts": 2}
        splits = {s: pq.read_table(output / f"{s}.parquet", columns=["source_id"]).column(0).to_pylist()
                  for s in ("train", "validation", "test")}
        assert sorted(ids for ids in splits.values() if ids) in ([["a", "b"]], [["b", "a"]])
        orders.append(splits)
    assert orders[0] == orders[1]


def test_checksum_failure_does_not_publish_partial_output(tmp_path, importer):
    row = recording(tmp_path, "a", "Silav.", 150)
    row["audio_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        importer([manifest(tmp_path, [row])], tmp_path / "parquet")
    assert not (tmp_path / "parquet").exists()


def test_dataset_uses_configured_pack_for_phone_durations_and_voicing(tmp_path):
    # The last Turkish vowel is outside the smaller Kurmancî inventory. The
    # dataset must honor its own config even if another pack is bound for text.
    prev = lang.current().code
    try:
        lang.set_language("ku")
        pack = lang.get("tr")
        config = Config(language="tr", speakers=("reader",))
        vowel = pack.symbol_to_id[pack.vowels[-1]]
        assert vowel not in lang.current().phone_ids
        (tmp_path / "annotations.json").write_text(json.dumps({"complete": True, "fingerprint": "x"}))
        row = {"id": "x", "tokens": [vowel, pack.symbol_to_id["."]], "stress": [0, 0], "frames": 2,
               "durations": [2, 0], "frontend": frontend_fingerprint(pack),
               "acoustic": config.acoustic_fingerprint, "annotation": "x", "speaker": "reader", "path": "x.pt"}
        path = tmp_path / "train.jsonl"
        path.write_text(json.dumps(row))
        torch.save({"wave": torch.zeros(2 * config.hop), "prosody": torch.zeros(2, 3),
                    "mel": torch.zeros(2, config.n_mels)}, tmp_path / "x.pt")
        dataset = AnnotatedDataset(path, config, tmp_path, voiced_vowels=True)
        assert dataset[0]["prosody"][:, 1].tolist() == [1, 1]
        path.write_text(json.dumps({**row, "durations": [0, 2]}))
        with pytest.raises(ValueError, match="phoneme without frames"):
            AnnotatedDataset(path, config, tmp_path)
    finally:
        lang.set_language(prev)

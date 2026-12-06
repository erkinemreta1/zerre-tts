"""Import verified single-speaker Kurmancî recordings into 24 kHz source Parquets (CPU).

    python scripts/prepare_kurmanji.py --manifests source/train.tsv source/test.tsv \
        --output data/ku/source --speaker-id reader1 --source-url URL --source-license LICENSE

UTF-8 TSV columns: audio (relative to each manifest), text, speaker_id. Also
accepts the FLEURS extractor's kurdish column and Multi-CAST's audio_path,
start_s/end_s segment boundaries. Optional columns: id/source_id/segment_id,
split, source_url, source_license, origin, audio_sha256 (original file hash),
review_flags. Rows flagged for review are excluded. A speaker ID represents the
source's identification of a speaker; this script does not infer voice identity.

Output: train/validation/test.parquet, report.json and rejected.jsonl. Use each
Parquet with the corresponding --split of zerre.prepare and a single-voice ku
config with the matching voice ID (default KM01).
"""

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import soxr

from zerre.config import Config
from zerre.journal import file_hash
from zerre.prepare import MIN_FRAMES

from build_parquet import TARGET_RATE, encode, normalize, source_schema, split_of

SPLITS = ("train", "validation", "test")
SPLIT_ALIASES = {"dev": "validation", "valid": "validation"}


def read_manifests(paths):
    rows = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            columns = set(reader.fieldnames or [])
            if ("speaker_id" not in columns or not columns.intersection(("audio", "audio_path"))
                    or not columns.intersection(("text", "kurdish"))):
                raise ValueError(f"{path}: expected speaker_id, audio/audio_path and text/kurdish")
            for row in reader:
                label = f"{path}:{reader.line_num}"
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"{label}: wrong number of TSV fields")
                speaker = row["speaker_id"].strip()
                if not speaker:
                    raise ValueError(f"{label}: missing speaker_id")
                audio = (row.get("audio") or row.get("audio_path") or "").strip()
                if not audio:
                    raise ValueError(f"{label}: missing audio path")
                split = row.get("split", "").strip().lower()
                split = SPLIT_ALIASES.get(split, split)
                if split and split not in SPLITS:
                    raise ValueError(f"{label}: unknown split {split!r}")
                text = normalize(row.get("text") or row.get("kurdish") or "")
                key = " ".join(re.findall(r"[^\W_]+", text.casefold()))
                source_id = row.get("source_id") or row.get("segment_id") or row.get("id") or audio
                rows.append({**row, "speaker_id": speaker, "path": path.parent / audio, "source_id": source_id,
                             "split": split, "text": text, "key": key, "label": label})
    return rows


def segment_source(path, scratch, decoded):
    # Seeking directly into an MP3 can lose frames from the decoder's bit
    # reservoir. Decode the recording sequentially once before cutting clips.
    if path not in decoded:
        with sf.SoundFile(path) as source:
            if source.format in {"MPEG", "MP3", "OGG"}:
                dest = scratch / f"recording-{len(decoded)}.w64"
                with sf.SoundFile(dest, "w", source.samplerate, source.channels, format="W64", subtype="FLOAT") as out:
                    for block in source.blocks(blocksize=65536, dtype="float32"):
                        out.write(block)
                decoded[path] = dest
            else:
                decoded[path] = path
    return decoded[path]


def read_audio(row, config, scratch, decoded):
    path = row["path"]
    if row.get("start_s") or row.get("end_s"):
        path = segment_source(path, scratch, decoded)
    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        start, end = 0, len(audio)
        if row.get("start_s") or row.get("end_s"):
            if not row.get("start_s") or not row.get("end_s"):
                raise ValueError("incomplete segment bounds")
            start, end = (round(float(row[k]) * rate) for k in ("start_s", "end_s"))
            if not 0 <= start < end <= len(audio):
                raise ValueError("segment outside recording")
        frames = math.ceil((end - start) * TARGET_RATE / (rate * config.hop))
        if not MIN_FRAMES <= frames <= config.max_frames:
            return None, "duration outside model limits"
        audio.seek(start)
        wave = audio.read(end - start, dtype="float32", always_2d=True)
        if len(wave) != end - start:
            raise ValueError("truncated audio")
        wave = wave.mean(axis=1)
    if rate != TARGET_RATE:
        wave = soxr.resample(wave, rate, TARGET_RATE, quality="VHQ")
    if not np.isfinite(wave).all():
        return None, "nonfinite audio"
    if not MIN_FRAMES <= math.ceil(len(wave) / config.hop) <= config.max_frames:
        return None, "duration outside model limits"
    if np.max(np.abs(wave)) > 1.01:
        return None, "out-of-range amplitude"
    if np.sqrt(np.mean(wave ** 2)) < 1e-5:
        return None, "effectively silent"
    return wave, None


def import_manifest(paths, output, speaker_id=None, voice_id="KM01", source_url=None, source_license=None):
    rows = read_manifests(paths)
    speakers = Counter(row["speaker_id"] for row in rows)
    if not speaker_id:
        if len(speakers) != 1:
            raise ValueError(f"expected one speaker; select --speaker-id from {dict(speakers)}")
        speaker_id = next(iter(speakers))
    if speaker_id not in speakers:
        raise ValueError(f"speaker {speaker_id!r} is absent")
    if not voice_id.strip():
        raise ValueError("empty voice_id")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    config = Config(language="ku", speakers=(voice_id,))
    chosen = [r for r in rows if r["speaker_id"] == speaker_id]
    official = defaultdict(set)
    for row in chosen:
        row["source_url"] = row.get("source_url") or source_url
        row["source_license"] = row.get("source_license") or source_license
        if not row["source_url"] or not row["source_license"]:
            raise ValueError(f"{row['label']}: supply source URL and license")
        if row["split"]:
            official[row["key"]].add(row["split"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary)
        result = scratch / "result"
        result.mkdir()
        rejected, candidates, original_hashes, decoded = [], [], {}, {}
        texts_by_audio = defaultdict(set)
        for row in chosen:
            reason = None
            if row.get("review_flags", "").strip():
                reason = "source review flag"
            elif not row["key"]:
                reason = "empty transcript"
            else:
                expected = row.get("audio_sha256", "").strip().lower()
                path = row["path"]
                if expected:
                    if path not in original_hashes:
                        original_hashes[path] = file_hash(path)
                    if original_hashes[path] != expected:
                        raise ValueError(f"{row['label']}: original audio SHA-256 mismatch")
                try:
                    wave, reason = read_audio(row, config, scratch, decoded)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ValueError(f"{row['label']}: cannot read {path}: {exc}") from exc
            if reason:
                rejected.append({"source_id": row["source_id"], "reason": reason})
                continue
            data = encode(wave)
            digest = hashlib.sha256(data).hexdigest()
            spool = scratch / digest
            if not spool.exists():
                spool.write_bytes(data)
            texts_by_audio[digest].add(row["key"])
            candidates.append({**row, "audio_hash": digest, "samples": len(wave)})

        # Prefer held-out official data to overlapping train rows. Never move an
        # official row to a different split. Ties are independent of TSV order.
        priority = {"test": 0, "validation": 1, "train": 2, "": 3}
        candidates.sort(key=lambda r: (priority[r["split"]], r["audio_hash"], r["source_id"], r["text"], r["source_url"]))
        kept, used_audio = defaultdict(list), set()
        for row in candidates:
            digest, key = row["audio_hash"], row["key"]
            declared = official[key]
            split = row["split"] or split_of(key)
            reason = None
            if len(texts_by_audio[digest]) > 1:
                reason = "identical audio with conflicting transcripts"
            elif declared and row["split"] != min(declared, key=priority.get):
                if row["split"] or declared != {"train"}:
                    reason = "overlap with official split"
                else:
                    split = "train"
            if not reason and digest in used_audio:
                reason = "duplicate audio"
            if reason:
                rejected.append({"source_id": row["source_id"], "reason": reason})
                continue
            used_audio.add(digest)
            kept[split].append(row)
        if not used_audio:
            raise ValueError(f"no usable recordings: {dict(Counter(r['reason'] for r in rejected))}")

        schema = source_schema().append(pa.field("source_speaker_id", pa.string()))
        counts = {}
        for split in SPLITS:
            total = sum(r["samples"] for r in kept[split])
            counts[split] = {"clips": len(kept[split]), "seconds": total / TARGET_RATE}
            with pq.ParquetWriter(result / f"{split}.parquet", schema) as writer:
                for offset in range(0, len(kept[split]), 16):
                    batch = []
                    for row in kept[split][offset:offset + 16]:
                        digest = row["audio_hash"]
                        batch.append({
                            "id": f"{voice_id}-{digest}", "voice_id": voice_id, "source_speaker_id": speaker_id,
                            "text_id": hashlib.sha256(row["key"].encode()).hexdigest(), "text": row["text"],
                            "split": split, "category": row.get("category") or "speech",
                            "origin": row.get("origin") or row["source_url"], "source_id": row["source_id"],
                            "source_url": row["source_url"], "source_license": row["source_license"],
                            "sample_rate": TARGET_RATE, "duration_seconds": row["samples"] / TARGET_RATE,
                            "audio": {"bytes": (scratch / digest).read_bytes(), "path": None},
                        })
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        report = {"input_rows": len(rows), "input_speakers": dict(speakers), "selected_rows": len(chosen),
                  "source_speaker_id": speaker_id, "voice_id": voice_id, "splits": counts,
                  "unique_accepted_texts": len({r["key"] for group in kept.values() for r in group}),
                  "rejected": dict(Counter(r["reason"] for r in rejected))}
        (result / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (result / "rejected.jsonl").open("w", encoding="utf-8") as stream:
            for entry in rejected:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        result.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speaker-id", help="source identity to keep when the input contains several speakers")
    parser.add_argument("--voice-id", default="KM01")
    parser.add_argument("--source-url")
    parser.add_argument("--source-license")
    args = parser.parse_args()
    report = import_manifest(args.manifests, args.output, args.speaker_id, args.voice_id, args.source_url, args.source_license)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

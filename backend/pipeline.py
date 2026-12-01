import importlib.metadata
import hashlib
import json
import platform
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import numpy as np
import soundfile as sf
from .audio import load_audio, enhance, detect_speech, AudioError
from .checklist import analyze
from .config import Config
from .storage import Store


@lru_cache(maxsize=2)
def load_model(name, device, compute_type, cache_dir):
    from faster_whisper import WhisperModel
    preloaded = Path(cache_dir) / ("preloaded-" + name)
    registry=json.loads((Path(__file__).parent/"model_info.json").read_text(encoding="utf-8"))
    entry=registry.get("models",{}).get(name)
    if entry and not (preloaded / "provenance.json").is_file():
        from huggingface_hub import snapshot_download
        files = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
        snapshot_download(entry["repository"], revision=entry["revision"],
                          local_dir=str(preloaded), allow_patterns=list(files))
        hashes = {file: {"sha256": hashlib.sha256((preloaded/file).read_bytes()).hexdigest(),
                         "bytes": (preloaded/file).stat().st_size} for file in files}
        if hashes["model.bin"]["sha256"] != entry["files"]["model.bin"]["sha256"]:
            raise RuntimeError("Downloaded model failed its pinned checksum verification.")
        (preloaded/"provenance.json").write_text(json.dumps({"repository":entry["repository"],
            "revision":entry["revision"],"files":hashes},indent=2),encoding="utf-8")
    selected = str(preloaded) if (preloaded / "provenance.json").is_file() else name
    return WhisperModel(selected, device=device, compute_type=compute_type, download_root=cache_dir)


_PIPELINE_FINGERPRINT = hashlib.sha256(b"".join((Path(__file__).parent/name).read_bytes()
    for name in ("audio.py","pipeline.py","checklist.py","config.py","model_info.json"))).hexdigest()


def pipeline_fingerprint():
    """Identify code loaded by this process, even if files change during a run."""
    return _PIPELINE_FINGERPRINT


def environment():
    packages = {}
    for name in ("faster-whisper", "ctranslate2", "onnxruntime", "numpy", "scipy", "soundfile", "noisereduce", "streamlit"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {"platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor(), "packages": packages}


def transcribe(samples, regions, config):
    model = load_model(config.model, config.device, config.compute_type,
                       str(Path(config.runtime) / "models"))
    # Preserve the whole call's time axis and sentence context. Whisper handles
    # its own 30-second windows; short VAD fragments must not become separate calls.
    segments, _ = model.transcribe(samples, language=config.language, beam_size=5,
        condition_on_previous_text=False, vad_filter=False, word_timestamps=True,
        temperature=(0.0,0.2,0.4), hallucination_silence_threshold=2.0)
    transcript = []
    duration=len(samples)/config.sample_rate
    for seg in segments:
        text = seg.text.strip()
        if not text or (seg.no_speech_prob > .6 and seg.avg_logprob < -1):
            continue
        if not any(seg.end > r["start"] and seg.start < r["end"] for r in regions):
            continue
        words = [{"start": round(max(0,w.start), 3), "end": round(min(duration,w.end), 3),
                  "word": w.word, "probability": float(w.probability)} for w in (seg.words or [])]
        # Keep sentence-sized evidence without breaking audio into short fragments.
        groups, group = [], []
        for word in words:
            group.append(word)
            if re.search(r"[.!?]$", word["word"].strip()):
                groups.append(group); group = []
        if group: groups.append(group)
        if len(groups) <= 1:
            transcript.append({"start": round(max(0,seg.start), 3),
                "end": round(min(duration,seg.end), 3), "text": text,
                "words": words, "avg_logprob": float(seg.avg_logprob), "role": "unknown"})
        else:
            for group in groups:
                transcript.append({"start": group[0]["start"], "end": group[-1]["end"],
                    "text": " ".join(w["word"].strip() for w in group), "words": group,
                    "avg_logprob": float(seg.avg_logprob), "role": "unknown"})
    joined=[]
    for segment in transcript:
        if joined and not re.search(r"[.!?]$",joined[-1]["text"]) and segment["start"]-joined[-1]["end"] <= 1.0:
            previous=joined[-1]
            previous["text"] += " " + segment["text"]
            previous["end"]=segment["end"]
            previous["words"] += segment["words"]
            previous["avg_logprob"]=min(previous["avg_logprob"],segment["avg_logprob"])
        else:
            joined.append(segment)
    return joined


def process_file(path, config=None):
    config = config or Config()
    store = Store(config.runtime)
    call_id = str(uuid.uuid4())
    folder = store.root / "calls" / call_id
    folder.mkdir(parents=True)
    started = time.perf_counter()
    result = {"schema_version": 1, "call_id": call_id, "filename": Path(path).name,
              "created_at": datetime.now(timezone.utc).isoformat(), "status": "processing",
              "config": config.to_dict(), "pipeline_fingerprint": pipeline_fingerprint(), "environment": environment(), "metadata": {},
              "speech_segments": [], "transcript_segments": [], "transcript": "",
              "checklist": None, "metrics": {}, "artifacts": {}, "warnings": [], "error": None}
    provenance = Path(config.runtime) / "models" / ("preloaded-" + config.model) / "provenance.json"
    if provenance.is_file():
        result["environment"]["model_provenance"] = json.loads(provenance.read_text(encoding="utf-8"))
    stage = "validation"
    try:
        samples, meta, silent = load_audio(path, config)
        meta["language"] = config.language
        meta["language_source"] = "configured, not automatically inferred"
        result["metadata"] = meta
        result["metadata"]["recognition_strategy"] = "full recording context; VAD-gated output; Whisper internal windows"
        original = folder / ("original" + Path(path).suffix.lower())
        shutil.copyfile(path, original)
        result["artifacts"]["original"] = str(original)
        prepared = folder / "prepared.wav"
        sf.write(prepared, samples, config.sample_rate)
        result["artifacts"]["prepared"] = str(prepared)
        if silent:
            result["status"] = "no_speech"
            result["warnings"].append("Silent or near-silent input: ASR was not run.")
        else:
            stage = "enhancement"
            chosen = enhance(samples, config.sample_rate) if config.enhancement else samples
            result["metadata"]["enhancement"] = "nonstationary spectral gating, strength=0.65" if config.enhancement else "disabled (comparison baseline)"
            if config.enhancement:
                enhanced = folder / "enhanced.wav"
                sf.write(enhanced, chosen, config.sample_rate)
                result["artifacts"]["enhanced"] = str(enhanced)
            stage = "speech_detection"
            tick = time.perf_counter()
            regions = detect_speech(chosen, config.sample_rate, config.vad_method)
            result["metrics"]["vad_seconds"] = time.perf_counter() - tick
            result["speech_segments"] = regions
            result["metrics"]["speech_seconds"] = sum(r["end"] - r["start"] for r in regions)
            if not regions:
                result["status"] = "no_speech"
                result["warnings"].append("VAD found no usable speech: ASR was not run. Quiet speech may be missed.")
            else:
                stage = "recognition"
                tick = time.perf_counter()
                segments = transcribe(chosen, regions, config)
                if provenance.is_file():
                    result["environment"]["model_provenance"] = json.loads(provenance.read_text(encoding="utf-8"))
                result["metrics"]["asr_seconds"] = time.perf_counter() - tick
                result["transcript_segments"] = segments
                result["transcript"] = " ".join(s["text"] for s in segments)
                words=[w for s in segments for w in s.get("words",[])]
                low=[w for w in words if w["probability"] < .55]
                result["metrics"]["low_confidence_words"] = len(low)
                result["metrics"]["recognized_words"] = len(words)
                result["metrics"]["mean_word_probability"] = sum(w["probability"] for w in words)/len(words) if words else None
                if words and len(low)/len(words) > .15:
                    result["warnings"].append("Several words have low model confidence. Replay the highlighted transcript before using the checklist. Confidence is not measured accuracy.")
                result["checklist"] = analyze(segments, config.closing_fraction)
                result["status"] = "completed" if segments else "no_transcript"
                if not segments:
                    result["warnings"].append("Speech was detected but ASR returned no usable transcript.")
            result["warnings"].append("ASR and checklist outputs require human review; no speaker identity or customer acceptance is verified.")
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
    result["metrics"]["processing_seconds"] = time.perf_counter() - started
    duration = result["metadata"].get("duration_seconds", 0)
    result["metrics"]["real_time_factor"] = result["metrics"]["processing_seconds"] / duration if duration else None
    result["metrics"]["timing_note"] = "Audio pipeline wall time before result persistence; includes cold model loading/download if applicable. No accuracy score is inferred."
    store.save(result)
    return result


def process_batch(paths, config=None, progress=None):
    paths=list(paths)
    results=[]
    for i,path in enumerate(paths):
        result=process_file(path,config)
        results.append(result)
        if progress:progress(i+1,len(paths),result)
    counts = {key: sum(r["status"] == key for r in results)
              for key in ("completed", "failed", "no_speech", "no_transcript")}
    return {"counts": counts, "results": results}

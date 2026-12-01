"""One dataset file: draft references, human review and analysis links.

Machine-generated candidates are never marked human-verified automatically.
"""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from .config import ROOT, Config
from .pipeline import process_file, pipeline_fingerprint
from .storage import Store

DATASET = ROOT / "data" / "dataset.json"
LABELS = ("unlabelled", "present", "absent", "ambiguous", "not_applicable")


def load(path=None):
    return json.loads(Path(path or DATASET).read_text(encoding="utf-8"))


def save(data, path=None):
    target = Path(path or DATASET)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)


def recording_path(record, path=None):
    base = Path(path or DATASET).resolve().parent
    audio = (base / record["audio"]).resolve()
    if base not in audio.parents:
        raise ValueError("Recording path must stay inside the data folder.")
    return audio


def review_ready(record):
    return bool(record.get("reference_verified") and record.get("reference_text", "").strip()
                and record.get("permission_basis") and all(record.get("labels", {}).get(k) in LABELS[1:]
                for k in ("action", "timeframe", "acknowledgement")))


def signature(data, split):
    content = [{k: r.get(k) for k in ("id", "audio", "sha256", "reference_text", "reference_verified", "labels")}
               for r in data["recordings"] if r["split"] == split]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def save_review(ident, text, labels, notes, confirmed, path=None):
    if not confirmed:
        raise ValueError("Listen to the recording and confirm your review before saving.")
    if not text.strip():
        raise ValueError("The checked reference transcript cannot be empty.")
    if any(labels.get(k) not in LABELS[1:] for k in ("action", "timeframe", "acknowledgement")):
        raise ValueError("Choose a human label for all three checklist items.")
    if any(v in {"ambiguous", "not_applicable"} for v in labels.values()) and not notes.strip():
        raise ValueError("Explain ambiguous or not-applicable decisions in the notes.")
    data = load(path)
    row = next(r for r in data["recordings"] if r["id"] == ident)
    row.update(reference_text=text.strip(), labels=labels, annotation_notes=notes.strip(),
               reference_verified=True, reference_origin="participant_listened_and_checked",
               reviewed_at=datetime.now(timezone.utc).isoformat())
    if row["split"] == "validation":
        data.pop("frozen_settings", None)
        data.pop("frozen_validation_signature", None)
    save(data, path)


def analyze_record(ident, config=None, path=None):
    config = config or Config()
    data = load(path)
    row = next(r for r in data["recordings"] if r["id"] == ident)
    audio = recording_path(row, path)
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    if row.get("sha256") != digest:
        raise ValueError("The recording changed after import. Recheck its reference before processing.")
    code_hash=pipeline_fingerprint()
    key = hashlib.sha256((json.dumps(config.to_dict(), sort_keys=True)+code_hash).encode()).hexdigest()
    cached = Store(config.runtime).get(row.get("analyses", {}).get(key, ""))
    if cached and cached["status"] == "completed":
        return cached
    result = process_file(audio, config)
    result["data_origin"] = "consented_single_speaker_roleplay"
    result["dataset_id"] = ident
    Store(config.runtime).save(result)
    # Recognition may take time. Reload before merging so a saved human review
    # is never replaced by the older copy read before processing began.
    data=load(path)
    row=next(r for r in data["recordings"] if r["id"]==ident)
    row.setdefault("analyses", {})[key] = result["call_id"]
    row["latest_call_id"] = result["call_id"]
    if not row.get("reference_text", "").strip() and result["transcript"]:
        row["reference_text"] = result["transcript"]
        row["reference_origin"] = "asr_draft_unverified"
    save(data, path)
    return result


def batch_preview(splits=("development", "validation"), config=None, path=None, progress=None):
    rows = [r for r in load(path)["recordings"] if r["split"] in splits]
    results = []
    for i, row in enumerate(rows):
        result = analyze_record(row["id"], config, path)
        results.append(result)
        if progress: progress(i+1, len(rows), row["id"])
    return results


def report_current(data, split):
    result = data.get("evaluations", {}).get(split)
    return bool(result and result.get("reference_signature") == signature(data, split)
        and result.get("pipeline_fingerprint")==pipeline_fingerprint())


def evaluate(split, config=None, path=None, output=None):
    from .evaluation import run_evaluation
    config = config or Config()
    data = load(path)
    rows = [r for r in data["recordings"] if r["split"] == split]
    if not rows or not all(review_ready(r) for r in rows):
        raise ValueError("All recordings in this split need a checked transcript, three human labels, and permission.")
    if split == "test":
        if not data.get("frozen_settings") or data.get("frozen_validation_signature") != signature(data, "validation") or data.get("frozen_pipeline_fingerprint")!=pipeline_fingerprint():
            raise ValueError("Run validation and freeze its settings before final testing.")
        config = Config(**data["frozen_settings"], runtime=config.runtime)
    output = Path(output) if output else Path(config.runtime) / "evaluation" / split
    result = run_evaluation(path or DATASET, config, output, split)
    data = load(path)
    result["reference_signature"] = signature(data, split)
    result["pipeline_fingerprint"] = pipeline_fingerprint()
    result["output_folder"] = str(output)
    data.setdefault("evaluations", {})[split] = result
    save(data, path)
    return result


def freeze_settings(config=None, path=None):
    config = config or Config()
    data = load(path)
    if not report_current(data, "validation"):
        raise ValueError("Complete a current validation evaluation before freezing settings.")
    measured = data["evaluations"]["validation"]["configurations"]["original"]["config"]
    keys = ("model", "device", "compute_type", "language", "vad_method", "closing_fraction")
    settings = {k: measured[k] for k in keys}
    if any(config.to_dict()[k] != settings[k] for k in keys):
        raise ValueError("Sidebar settings changed after validation. Restore them or rerun validation first.")
    data["frozen_settings"] = settings
    data["frozen_validation_signature"] = signature(data, "validation")
    data["frozen_pipeline_fingerprint"] = pipeline_fingerprint()
    save(data, path)


def export_report(path=None):
    """Generate one readable Markdown report using measured results only."""
    data = load(path)
    rows = data["recordings"]
    reviewed = sum(review_ready(r) for r in rows)
    duration = sum(r.get("metadata", {}).get("duration_seconds", 0) for r in rows)
    counts={s:sum(r["split"]==s for r in rows) for s in ("development","validation","test")}
    lines = ["# Call Closure Auditor - Project Report", "",
        "**Ch Mubashir | SAP 56892 | Speech Processing**", "",
        "## Problem and goal", "Support calls may end without a clear action, timeframe or acknowledgement. This local prototype finds candidate evidence and helps a human reviewer inspect it.", "",
        "## Implementation", "Python and Streamlit provide the interface. Audio preparation, spectral-gating enhancement, Silero ONNX VAD and local Whisper tiny.en recognition form the speech pipeline. Custom phrase/context rules produce the checklist. SQLite stores calls and separate reviews. Original recordings are retained; no paid transcription service is used.", "",
        "Audio -> validation/preparation -> enhancement -> VAD -> ASR -> closing rules -> storage/review.", "",
        "Default settings: mono 16 kHz processing; CPU/int8 Whisper tiny.en, English, beam size 3 and word timestamps. VAD uses threshold 0.5, minimum speech 150 ms, silence 400 ms and padding 150 ms. Nonstationary spectral gating uses strength 0.65. Speech windows are at most 30 seconds; their boundaries can lose context. The closing window is the last 30 percent of transcript segments plus two preceding segments. Settings must be selected using validation data.", "",
        "Design rationale: small local models fit the approximately 8 GB development laptop; pretrained models avoid training a new acoustic model. Noise reduction is compared with the original-signal pipeline rather than assumed beneficial. A rule-based checklist is explainable but incomplete; evidence playback supports human correction.", "",
        "## Dataset", f"{len(rows)} consented single-speaker English role-play recordings; {duration/60:.2f} minutes total. Splits: {counts['development']} development, {counts['validation']} validation, {counts['test']} test. Human-checked references and labels: {reviewed}/{len(rows)}. One participant performs both roles; this does not establish speaker-independent performance. Recording-script references remain drafts until the participant listens and confirms them.", "",
        "## Evaluation method", "WER = (substitutions + deletions + insertions) / reference words, aggregated by total reference-word counts. Failed speech calls count as empty predictions. Checklist precision/recall treats detected as positive; ambiguous/not-applicable gold labels are excluded and counted. RTF = processing seconds / audio seconds. Compare the same model with enhancement off/on; reserve final test data after validation choices. Reference text is never supplied to ASR.", "",
        "## Evaluation status"]
    for split in ("development", "validation", "test"):
        lines += ["", f"### {split.title()}"]
        if not report_current(data, split):
            lines += ["Pending checked references/labels and a current evaluation. No accuracy score is claimed."]
            continue
        result = data["evaluations"][split]
        lines += ["| Configuration | WER | Mean processing seconds | Mean RTF | Completed / failed |",
                  "|---|---:|---:|---:|---|"]
        for name, metrics in result["configurations"].items():
            counts = metrics["batch_counts"]
            value = "N/A" if metrics["wer"] is None else f"{metrics['wer']*100:.2f}%"
            rtf = "N/A" if metrics["mean_rtf"] is None else f"{metrics['mean_rtf']:.3f}"
            lines.append(f"| {name} | {value} | {metrics['mean_processing_seconds']:.2f} | {rtf} | {counts['completed']} / {counts['failed']} |")
        lines += ["", "| Configuration / item | Precision | Recall | Excluded gold |", "|---|---:|---:|---:|"]
        for name, metrics in result["configurations"].items():
            for item, score in metrics.get("checklist_on_asr", {}).items():
                precision = "N/A" if score["precision"] is None else f"{score['precision']*100:.2f}%"
                recall = "N/A" if score["recall"] is None else f"{score['recall']*100:.2f}%"
                lines.append(f"| {name} / {item} | {precision} | {recall} | {score['excluded_ambiguous_or_unlabelled']} |")
        lines += ["", "Timings include actual loading where applicable and are not a controlled speed comparison."]
        folder=Path(result["output_folder"])
        errors_path=folder/"errors.json"
        if errors_path.is_file():
            errors=json.loads(errors_path.read_text(encoding="utf-8"))
            explained=[error for error in errors if error.get("human_analysis", "").strip()]
            lines += ["", f"Human-explained error examples: {len(explained)}. At least five are required for the course report."]
            for error in explained:
                lines += ["", f"### {error['id']} / {error['configuration']} error",
                    "Checked reference: " + error["reference"], "",
                    "System prediction: " + (error["prediction"] or "[empty]"), "",
                    "Human analysis: " + error["human_analysis"].strip()]
    previews=[]
    store=Store(Config().runtime)
    for row in rows:
        result=store.get(row.get("latest_call_id",""))
        if result:previews.append(result)
    if previews:
        completed=sum(r["status"]=="completed" for r in previews)
        mean=sum(r["metrics"]["processing_seconds"] for r in previews)/len(previews)
        lines += ["", "## Observed operational preview",f"Processed {len(previews)} dataset recordings; {completed} completed. Mean recorded processing time: {mean:.2f} seconds per call. These are pipeline-operation measurements, not transcription accuracy."]
        if not report_current(data,"test"):
            lines += ["Final-test accuracy is pending checked references and a current evaluation after validation settings are frozen."]
        env=previews[0].get("environment",{})
        lines += [f"Recorded environment: Python {env.get('python','unknown')}; CPU {env.get('processor','unknown')}; model {previews[0]['config']['model']} / {previews[0]['config']['compute_type']}. Exact package versions and model provenance are stored with each call."]
    test_log=ROOT/"runtime/test_results.log"
    if test_log.exists():
        import re
        matches=re.findall(r"(\d+) passed[^\n]*",test_log.read_text(encoding="utf-8",errors="replace"))
        if matches:lines += ["",f"Most recent automated run: {matches[-1]} passing tests."]
    if (ROOT/"docs/Speech_Examples.png").exists():
        lines += ["", "## Speech-activity examples", "![Development examples; shaded intervals are detected speech](Speech_Examples.png)"]
    lines += ["", "## Reliability and limitations", "The automated suite covers audio formats, silence, corrupt inputs, batch isolation, storage, rules, dataset-review gates and startup. Synthetic smoke checks are functional evidence only. Rules may miss paraphrases or associate the wrong nearby statement. Speaker roles and customer understanding are not verified. No emotion, health or identity inference is performed.", "",
        "## Course completion requirements", "Confirm references and labels by listening, freeze validation settings, run the final split, inspect at least two VAD examples and explain at least five actual errors. The status sections above show which evaluation evidence is available. Do not present AI drafts as checked truth.", "",
        "## Sources", "Course_Brief.pdf; github.com/SYSTRAN/faster-whisper; github.com/snakers4/silero-vad; github.com/timsainb/noisereduce; pyav.org; docs.streamlit.io."]
    target = ROOT / "docs" / "Report.md"
    target.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return target

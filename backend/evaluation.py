"""Held-out experiments. No reference text is ever sent into ASR."""
import csv
import hashlib
import json
import re
from pathlib import Path
from dataclasses import replace
import numpy as np
from .pipeline import process_file, environment
from .checklist import analyze


def normalize(text):
    # Preserve numerical spelling: "2" and "two" are not silently equated.
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def word_errors(reference, hypothesis):
    r, h = normalize(reference), normalize(hypothesis)
    previous = [(j, 0, 0, j) for j in range(len(h) + 1)]
    for i, ref in enumerate(r, 1):
        current = [(i, 0, i, 0)]
        for j, hyp in enumerate(h, 1):
            if ref == hyp:
                current.append(previous[j - 1])
            else:
                sub, delete, insert = previous[j-1], previous[j], current[j-1]
                options = [(sub[0]+1, sub[1]+1, sub[2], sub[3]),
                           (delete[0]+1, delete[1], delete[2]+1, delete[3]),
                           (insert[0]+1, insert[1], insert[2], insert[3]+1)]
                current.append(min(options, key=lambda t: t[0]))
        previous = current
    e, s, d, ins = previous[-1]
    return {"reference_words": len(r), "errors": e, "substitutions": s,
            "deletions": d, "insertions": ins, "wer": e / len(r) if r else None}


def plot_vad(result, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    samples, sr = sf.read(result["artifacts"]["prepared"])
    stride = max(1, len(samples) // 20000)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(np.arange(0, len(samples), stride)/sr, samples[::stride], lw=.5, color="#596c80")
    for i, seg in enumerate(result["speech_segments"]):
        ax.axvspan(seg["start"], seg["end"], alpha=.25, color="#14b8a6", label="Detected speech" if i == 0 else None)
    ax.set(xlabel="Seconds (original timeline)", ylabel="Amplitude",
           title=f"VAD: {result['filename']} | enhancement={result['config']['enhancement']}")
    if result["speech_segments"]:
        ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(target, dpi=130); plt.close(fig)


def plot_examples(examples, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    if not examples: return
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.3*len(examples)), squeeze=False)
    for ax, result in zip(axes[:,0], examples):
        samples,sr=sf.read(result["artifacts"]["prepared"])
        stride=max(1,len(samples)//16000)
        ax.plot(np.arange(0,len(samples),stride)/sr,samples[::stride],lw=.5,color="#52677b")
        for region in result["speech_segments"]:
            ax.axvspan(region["start"],region["end"],alpha=.25,color="#0e9f98")
        ax.set(title=f"{result['filename']} | enhancement={result['config']['enhancement']}",xlabel="Seconds")
    fig.tight_layout();fig.savefig(target,dpi=130);plt.close(fig)


def _scores(pairs):
    output = {}
    for item in ("action", "timeframe", "acknowledgement"):
        tp = fp = fn = tn = ambiguous = review = 0
        for gold, pred in pairs:
            expected = gold.get(item)
            if expected not in {"present", "absent"}:
                ambiguous += 1; continue
            actual = pred["items"][item]["status"]
            review += actual == "needs_review"
            positive = actual == "detected"
            tp += positive and expected == "present"
            fp += positive and expected == "absent"
            fn += not positive and expected == "present"
            tn += not positive and expected == "absent"
        output[item] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "needs_review": review, "excluded_ambiguous_or_unlabelled": ambiguous}
    return output


def run_evaluation(manifest, config, output, split="test"):
    manifest = Path(manifest).resolve()
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    recordings = raw["recordings"]
    ids = [r["id"] for r in recordings]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate IDs.")
    groups, audio_splits = {}, {}
    for r in recordings:
        group = r.get("group_id", r["id"])
        if group in groups and groups[group] != r["split"]:
            raise ValueError("A recording group appears across partitions (leakage).")
        groups[group] = r["split"]
        source = str((manifest.parent / r["audio"]).resolve()).casefold()
        if source in audio_splits and audio_splits[source] != r["split"]:
            raise ValueError("The same audio path appears across partitions (leakage).")
        audio_splits[source] = r["split"]
    selected = [r for r in recordings if r["split"] == split]
    if not selected:
        raise ValueError(f"No recordings for split '{split}'.")
    # Preflight all references and permissions before a long experiment.
    inputs = []
    for r in selected:
        if not r.get("permission_basis") or not r.get("reference_verified"):
            raise ValueError(f"{r['id']}: verified reference and permission_basis required.")
        audio = manifest.parent / r["audio"]
        if not audio.is_file():
            raise ValueError(f"{r['id']}: audio file is missing.")
        if r.get("sha256") and hashlib.sha256(audio.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"{r['id']}: recording changed after import; recheck the reference.")
        if "reference_text" in r:
            text = r["reference_text"].strip()
        else:
            reference = manifest.parent / r["reference"]
            if not reference.is_file():
                raise ValueError(f"{r['id']}: reference file is missing.")
            text = reference.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"{r['id']}: empty WER reference. Use silent files only in acceptance tests.")
        annotation = None
        if "labels" in r:
            annotation={"labels":r["labels"],"segments":r.get("reference_segments",[]) if r.get("reference_segments_verified") else []}
        elif r.get("annotation"):
            annotation = json.loads((manifest.parent/r["annotation"]).read_text(encoding="utf-8"))
        if annotation:
            if any(annotation.get("labels", {}).get(item) not in {"present", "absent", "ambiguous", "not_applicable"}
                   for item in ("action", "timeframe", "acknowledgement")):
                raise ValueError(f"{r['id']}: finish the checklist annotation labels before evaluation.")
        inputs.append((r, audio, text, annotation))
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    summary = {"split": split, "recordings": len(selected), "environment": environment(),
        "warnings": [], "configurations": {}, "rules": {
            "wer": "lowercase, punctuation removed, apostrophes retained; micro-average word counts; no number rewriting",
            "checklist": "detected is positive; needs_review is not positive; ambiguous/unlabelled gold excluded",
            "timing": "End-to-end includes cold loading where applicable; order original then enhanced; not a controlled speed benchmark."}}
    if split == "test" and len(selected) < 10:
        summary["warnings"].append("Fewer than 10 held-out recordings: course minimum NOT satisfied.")
    if not all(r.get("annotation") or r.get("labels") for r in selected):
        summary["warnings"].append("Some checklist annotations missing; feature metrics may be incomplete.")
    rows, failures, examples = [], [], []
    for enhanced in (False, True):
        name = "enhanced" if enhanced else "original"
        errors = words = 0
        pairs, reference_pairs, times, rtfs = [], [], [], []
        counts = {k: 0 for k in ("completed", "failed", "no_speech", "no_transcript")}
        for r, audio, reference, annotation in inputs:
            result = process_file(audio, replace(config, enhancement=enhanced))
            counts[result["status"]] += 1
            # A system failure is an empty hypothesis, not silently excluded from WER.
            metric = word_errors(reference, result["transcript"])
            errors += metric["errors"]; words += metric["reference_words"]
            times.append(result["metrics"]["processing_seconds"])
            if result["metrics"]["real_time_factor"] is not None:
                rtfs.append(result["metrics"]["real_time_factor"])
            rows.append({"id": r["id"], "configuration": name, "call_id": result["call_id"],
                         "status": result["status"], **metric,
                         "processing_seconds": times[-1], "real_time_factor": result["metrics"]["real_time_factor"]})
            if result["status"] != "completed" or metric["errors"]:
                failures.append({"id": r["id"], "configuration": name, "status": result["status"],
                    "reference": reference, "prediction": result["transcript"], "error": result["error"],
                    "word_errors":metric,"human_analysis":"",
                    "review_prompt":"Listen to the recording, identify the actual error and explain a possible cause and mitigation. Causes are hypotheses until checked."})
            if annotation:
                pred = result["checklist"] or analyze([])
                pairs.append((annotation["labels"], pred))
                if annotation.get("segments"):
                    reference_pairs.append((annotation["labels"], analyze(annotation["segments"], config.closing_fraction)))
            if len([r for r in examples if r["config"]["enhancement"] == enhanced]) < 2 and result["artifacts"].get("prepared"):
                examples.append(result)
        summary["configurations"][name] = {"config": replace(config, enhancement=enhanced).to_dict(),
            "wer": errors / words if words else None, "errors": errors, "reference_words": words,
            "mean_processing_seconds": sum(times)/len(times), "mean_rtf": sum(rtfs)/len(rtfs) if rtfs else None,
            "batch_counts": counts, "checklist_on_asr": _scores(pairs),
            "checklist_on_reference": _scores(reference_pairs)}
    with (output/"results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output/"errors.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    plot_examples(examples,output/"speech_examples.png")
    return summary

"""Deterministic baseline: evidence flags, not proof of understanding or compliance."""
import math
import re

VERBS = r"(?:send|arrange|call|contact|replace|refund|dispatch|escalate|schedule|email|investigate|check|review|open|raise|book|deliver|process|repair|update|follow up|follow-up|look into|get back to)"
ACTION = re.compile(r"\b(?:i|we)(?:\s+(?:will|can|am going to|are going to)|'ll)\s+(?:not\s+)?"+VERBS+r"\b|\b(?:please|you (?:will need to|need to|should))\s+(?:send|submit|restart|visit|email|call|return|check|upload|provide)\b|\b(?:a |the |your )?(?:replacement|refund|technician|engineer|email|confirmation|parcel|delivery)\s+(?:will be|is going to be)\s+(?:sent|arranged|processed|scheduled|dispatched|delivered|booked)\b", re.I)
PROVISIONAL = re.compile(r"\b(?:let (?:me|us)|i (?:need to|am checking|'m checking))\s*"+VERBS+r"\b|\bi(?:'m| am)\s+(?:checking|reviewing|investigating)\b", re.I)
TIME = re.compile(r"\b(?:tomorrow|today|tonight|next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|(?:on|by)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|(?:within|in|after)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twenty-four|twenty four|forty-eight|forty eight|a|an)\s+(?:working\s+|business\s+)?(?:minutes?|hours?|days?|weeks?)|(?:by|at)\s+(?:\d{1,2}(?::\d{2})?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*(?:a\.?m\.?|p\.?m\.?)|between\s+\d{1,2}\s*(?:am|pm)?\s+and\s+\d{1,2}\s*(?:am|pm)|by (?:the )?end of (?:the )?(?:day|week))\b", re.I)
ACCEPT = re.compile(r"\b(?:that (?:works|is fine|sounds good)|sounds good|i (?:agree|accept|confirm)|yes[, ]+(?:please proceed|that|please do|i agree)|please (?:proceed|go ahead))\b", re.I)
NEG = re.compile(r"\b(?:not|never|cannot|can't|won't|don't|do not|couldn't|wouldn't|no longer)\b", re.I)
VAGUE = re.compile(r"\b(?:soon|as soon as possible|later|look into|someone will|okay|ok|thank you|maybe|might|hopefully)\b", re.I)
REJECT = re.compile(r"\b(?:that (?:doesn't|does not|won't|will not) work|i (?:disagree|cannot accept|can't accept)|not (?:fine|okay|ok)|do not proceed|don't proceed|cancel (?:that|the plan))\b", re.I)


def _item(status="not_detected", reason="No explicit matching evidence in the analyzed region.", evidence=None):
    return {"status": status, "reason": reason, "evidence": evidence or []}


def analyze(segments, closing_fraction=.3):
    """segments: chronological {start,end,text}; role may be unknown.

    Fraction selects final transcript segments, with two context segments of lookback.
    No speaker identity is inferred. All links are conservative temporal heuristics.
    """
    if not 0 < closing_fraction <= 1:
        raise ValueError("closing_fraction must be in (0, 1].")
    clean = [dict(s, text=str(s["text"]).replace("\u2019", "'")) for s in segments if str(s.get("text", "")).strip()]
    clean.sort(key=lambda s: float(s["start"]))
    n = len(clean)
    start_index = max(0, n - math.ceil(n * closing_fraction) - 2) if n else 0
    selected = clean[start_index:]
    result = {k: _item() for k in ("action", "timeframe", "acknowledgement")}
    action_index = None
    for i, segment in enumerate(selected):
        text = segment["text"]
        evidence = {k: segment[k] for k in ("start", "end", "text")}
        match=ACTION.search(text)
        provisional=PROVISIONAL.search(text) if not match else None
        if match or provisional:
            # The latest candidate supersedes earlier candidates, including negated revisions.
            action_index = i
            uncertain = bool(provisional or NEG.search(text) or re.search(r"\b(?:might|maybe|if|can|look into|soon|as soon as possible)\b|\?", text, re.I))
            result["action"] = _item("needs_review" if uncertain else "detected",
                "A troubleshooting/provisional step was found, but no confirmed follow-up commitment." if provisional else
                "Negated, conditional, or proposed action needs review." if uncertain else
                "Explicit action-like statement detected; verify the final plan.", [evidence])
            result["timeframe"] = _item(reason="No explicit time linked to the latest action candidate.")
            result["acknowledgement"] = _item(reason="No explicit acknowledgement after the latest action candidate.")
        if action_index is not None and i - action_index <= 4:
            near = float(segment["start"]) - float(selected[action_index]["end"]) <= 45
            if near and TIME.search(text):
                uncertain = bool(NEG.search(text) or re.search(r"\b(?:yesterday|last|ago|started|happened|previously)\b|\?", text, re.I))
                result["timeframe"] = _item("needs_review" if uncertain else "detected",
                    "Possible historical, negated, or questioned time; verify its relation to the plan." if uncertain else
                    "Explicit time near the action; association requires human verification.", [evidence])
            acceptance=ACCEPT.search(text)
            follows_action=i > action_index or bool(match and acceptance and acceptance.start() > match.end())
            # Whisper can put both turns in one sentence. A trailing yes/okay is
            # still reviewable, while a yes before the action is not acceptance.
            brief_text=text[match.end():] if match and i==action_index else text if i>action_index else ""
            if near and follows_action and acceptance:
                uncertain = bool(NEG.search(text) or REJECT.search(text) or "?" in text)
                result["acknowledgement"] = _item("needs_review" if uncertain else "detected",
                    "Ambiguous acknowledgement; review the audio." if uncertain else
                    "Acknowledgement-like statement follows the action. Speaker role is unverified.", [evidence])
            elif near and re.search(r"\b(?:okay|ok|yes)\b", brief_text, re.I) and not result["acknowledgement"]["evidence"]:
                result["acknowledgement"] = _item("needs_review", "A brief acknowledgement alone does not establish acceptance.", [evidence])
            if near and REJECT.search(text):
                result["action"]["status"] = "needs_review"
                result["action"]["reason"] = "A subsequent rejection may invalidate the proposed action."
                result["acknowledgement"] = _item("needs_review", "Possible rejection of the plan.", [evidence])
    if action_index is None:
        vague = [{k: s[k] for k in ("start", "end", "text")} for s in selected if VAGUE.search(s["text"])]
        if vague:
            result["action"] = _item("needs_review", "Only vague closing language was found; no explicit supported action pattern.", vague[-2:])
    return {"items": result, "region": {"start": selected[0]["start"] if selected else 0,
            "end": selected[-1]["end"] if selected else 0, "fraction": closing_fraction,
            "context_lookback_segments": 2, "segments_analyzed": len(selected)},
            "notice": "Not detected means not found by these rules in this region. This is not an agent score or proof of understanding. Speaker roles are unverified."}

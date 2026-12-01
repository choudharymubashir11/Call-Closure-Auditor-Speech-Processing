import json
from pathlib import Path
from backend.checklist import analyze

CASES = json.loads((Path(__file__).resolve().parents[1]/"backend/demo.json").read_text())


def result(name):
    return analyze(CASES[name]["segments"],1)["items"]


def test_complete_plan():
    assert all(v["status"] == "detected" for v in result("Complete plan").values())


def test_time_missing():
    assert result("Missing timeframe")["timeframe"]["status"] == "not_detected"


def test_negated_action_is_not_positive():
    assert result("Negated action")["action"]["status"] == "needs_review"


def test_rejection_is_not_acceptance():
    items=result("Customer rejects plan")
    assert items["action"]["status"] == "needs_review"
    assert items["acknowledgement"]["status"] == "needs_review"


def test_history_is_not_deadline():
    assert result("Historical time is not a deadline")["timeframe"]["status"] == "not_detected"


def test_earlier_ack_does_not_confirm_later_action():
    assert result("Acknowledgement before final plan")["acknowledgement"]["status"] == "not_detected"


def test_new_action_resets_time_and_ack():
    items=result("Plan corrected later")
    assert items["timeframe"]["status"] == "not_detected"
    assert items["acknowledgement"]["status"] == "not_detected"


def test_short_ack_is_ambiguous():
    items=analyze([{"start":0,"end":2,"text":"We will send a router."},
                   {"start":3,"end":4,"text":"Okay."}],1)["items"]
    assert items["acknowledgement"]["status"] == "needs_review"


def test_empty():
    assert all(v["status"] == "not_detected" for v in analyze([])["items"].values())


def test_contracted_commitment():
    for text in ("We'll send a router tomorrow.", "We’ll send a router tomorrow."):
        items=analyze([{"start":0,"end":3,"text":text}],1)["items"]
        assert items["action"]["status"] == "detected"


def test_negation_without_vague_closing():
    items=analyze([{"start":0,"end":3,"text":"We will not send a router."}],1)["items"]
    assert items["action"]["status"] == "needs_review"


def test_late_region_excludes_early_plan():
    segments=[{"start":i*5,"end":i*5+4,"text":"Unrelated discussion."} for i in range(20)]
    segments[0]["text"]="We will send a router tomorrow."
    assert analyze(segments,.3)["items"]["action"]["status"] == "not_detected"


def test_short_closing_with_separate_yes_keeps_action_context():
    texts=["My router does not work.","We will send a replacement tomorrow.","Yes.","That works for me.","Thank you for calling."]
    segments=[{"start":i*3,"end":i*3+2,"text":text} for i,text in enumerate(texts)]
    assert all(v["status"]=="detected" for v in analyze(segments,.3)["items"].values())


def test_troubleshooting_step_is_reviewable_without_inventing_deadline():
    texts=["Yes, but the internet light keeps flashing.","Let me review the line test and check the available options.","Can you still hear me?"]
    items=analyze([{"start":i*4,"end":i*4+3,"text":text} for i,text in enumerate(texts)],1)["items"]
    assert items["action"]["status"]=="needs_review"
    assert items["timeframe"]["status"]=="not_detected"
    assert items["acknowledgement"]["status"]=="not_detected"


def test_passive_delivery_and_spoken_clock():
    items=analyze([{"start":0,"end":3,"text":"Your replacement will be sent by five pm."},
        {"start":4,"end":5,"text":"That sounds good."}],1)["items"]
    assert all(v["status"]=="detected" for v in items.values())


def test_acknowledgement_in_same_sentence_can_follow_action():
    items=analyze([{"start":0,"end":6,"text":"We will email the update tomorrow, yes that works for me."}],1)["items"]
    assert items["acknowledgement"]["status"]=="detected"


def test_follow_up_and_business_deadline():
    items=analyze([{"start":0,"end":4,"text":"I'll follow up by the end of the day."}],1)["items"]
    assert items["action"]["status"]=="detected" and items["timeframe"]["status"]=="detected"


def test_uncertain_yes_in_same_asr_sentence_is_reviewable():
    items=analyze([{"start":0,"end":6,"text":"We will send a router tomorrow, yes thanks for me."}],1)["items"]
    assert items["acknowledgement"]["status"]=="needs_review"


def test_prerequisite_does_not_replace_main_promise():
    texts=["We will send a router tomorrow.","That works for me.","Please keep your old router ready for collection."]
    items=analyze([{"start":i*3,"end":i*3+2,"text":text} for i,text in enumerate(texts)],1)["items"]
    assert all(v["status"]=="detected" for v in items.values())

from streamlit.testing.v1 import AppTest
from pathlib import Path
from backend.config import Config
from backend.storage import Store
from backend.checklist import analyze


def test_dashboard_has_three_work_tabs_and_no_presentation_instructions():
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=60).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs]==["Analyze calls","Dataset & results","Saved calls"]
    assert any(widget.label=="Recognition model" and widget.value=="base.en" for widget in app.selectbox)
    assert not any("How to present" in text.value for text in app.markdown)


def test_library_unknown_and_saved_result_render(tmp_path,monkeypatch):
    original=Config
    monkeypatch.setattr("backend.config.Config",lambda **kw:original(runtime=str(tmp_path/"runtime"),**kw))
    store=Store(str(tmp_path/"runtime"))
    segments=[{"start":0,"end":2,"text":"We will send a router tomorrow."},
              {"start":3,"end":4,"text":"That works for me."}]
    store.save({"call_id":"ui-fixture","created_at":"2026-11-29T00:00:00Z","filename":"ui-fixture.wav",
        "status":"completed","error":None,"warnings":["Unit-test fixture, not ASR evidence."],
        "metadata":{"duration_seconds":4},"metrics":{"processing_seconds":.1,"real_time_factor":.025},
        "artifacts":{},"speech_segments":[],"transcript_segments":segments,"checklist":analyze(segments,1)})
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=60).run()
    app.text_input[0].set_value("unknown").run()
    assert any("Call not found" in w.value for w in app.warning)
    app.text_input[0].set_value("ui-fixture").run()
    assert not app.exception
    assert any("ui-fixture" in c.value for c in app.caption)


def test_dataset_review_is_required_before_evaluation(tmp_path,monkeypatch):
    import hashlib
    import numpy as np
    import soundfile as sf
    from backend import dataset
    data_root=tmp_path/"data";(data_root/"audio").mkdir(parents=True)
    audio=data_root/"audio/call_01.wav";sf.write(audio,np.zeros(16000),16000)
    target=data_root/"dataset.json"
    record={"id":"call_01","split":"development","audio":"audio/call_01.wav",
        "sha256":hashlib.sha256(audio.read_bytes()).hexdigest(),"permission_basis":"unit fixture",
        "reference_text":"script draft","reference_verified":False,"reference_origin":"script_draft",
        "metadata":{"duration_seconds":1},"labels":{k:"unlabelled" for k in ("action","timeframe","acknowledgement")}}
    dataset.save({"schema_version":2,"recordings":[record],"evaluations":{}},target)
    monkeypatch.setattr(dataset,"DATASET",target)
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=60).run()
    assert not app.exception
    compare=next(b for b in app.button if b.label=="Run original vs enhanced comparison")
    assert compare.disabled
    next(b for b in app.button if b.label=="Save checked reference").click().run()
    assert any("confirm" in e.value for e in app.error)
    assert not dataset.load(target)["recordings"][0]["reference_verified"]
    for name in ("Action","Timeframe","Acknowledgement"):
        next(w for w in app.selectbox if w.label==name).set_value("present")
    next(c for c in app.checkbox if c.label.startswith("I listened to this recording")).check()
    next(b for b in app.button if b.label=="Save checked reference").click().run()
    assert not app.exception
    assert dataset.review_ready(dataset.load(target)["recordings"][0])

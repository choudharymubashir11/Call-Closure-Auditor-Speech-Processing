from dataclasses import replace
import json
import numpy as np
import pytest
import soundfile as sf
from backend.config import Config
from backend.audio import load_audio, AudioError
from backend.pipeline import process_file, process_batch
from backend.storage import Store
from backend.evaluation import word_errors, run_evaluation


@pytest.fixture
def config(tmp_path):
    return Config(runtime=str(tmp_path/"runtime"))


def wav(tmp_path, name="input.wav", silent=False, stereo=False, sr=16000):
    y=np.zeros(sr) if silent else .1*np.sin(2*np.pi*200*np.arange(sr)/sr)
    if stereo: y=np.column_stack([y,-y])
    path=tmp_path/name; sf.write(path,y,sr);return path


def test_silence_skips_asr(tmp_path,config,monkeypatch):
    monkeypatch.setattr("backend.pipeline.transcribe",lambda *a:pytest.fail("ASR must not run"))
    r=process_file(wav(tmp_path,silent=True),config)
    assert r["status"]=="no_speech" and r["transcript"]==""
    assert Store(config.runtime).get(r["call_id"])["status"]=="no_speech"


def test_invalid_file(tmp_path,config):
    path=tmp_path/"bad.wav";path.write_bytes(b"not audio")
    r=process_file(path,config)
    assert r["status"]=="failed" and r["error"]["stage"]=="validation"


def test_unsupported(tmp_path,config):
    path=tmp_path/"audio.txt";path.write_bytes(b"anything")
    with pytest.raises(AudioError,match="Unsupported"):
        load_audio(path,config)


def test_resample_and_phase_cancellation(tmp_path,config):
    y,meta,silent=load_audio(wav(tmp_path,stereo=True,sr=8000),config)
    assert len(y)==16000 and not silent
    assert "safeguard" in meta["channel_strategy"]


def test_duration_limit(tmp_path,config):
    with pytest.raises(AudioError,match="seconds"):
        load_audio(wav(tmp_path),replace(config,max_duration=.5))


def test_batch_keeps_other_results(tmp_path,config):
    a=wav(tmp_path,silent=True);b=tmp_path/"missing.wav"
    batch=process_batch([a,b],config)
    assert batch["counts"]["no_speech"]==1 and batch["counts"]["failed"]==1
    assert len(Store(config.runtime).list_calls())==2


def test_integration_contract_with_stub_asr(tmp_path,config,monkeypatch):
    # This proves orchestration only; it is explicitly not recognition accuracy evidence.
    monkeypatch.setattr("backend.pipeline.detect_speech",lambda *a:[{"start":0,"end":1}])
    monkeypatch.setattr("backend.pipeline.transcribe",lambda *a:[{"start":0,"end":1,"text":"We will send a router tomorrow."}])
    r=process_file(wav(tmp_path),replace(config,enhancement=True))
    assert r["status"]=="completed"
    assert r["checklist"]["items"]["action"]["status"]=="detected"
    assert r["metadata"]["enhancement"].startswith("nonstationary")
    assert all(__import__('pathlib').Path(v).exists() for v in r["artifacts"].values())
    json.dumps(r)


def test_store_unknown_review_and_delete(tmp_path,config):
    store=Store(config.runtime);assert store.get("unknown") is None
    r=process_file(wav(tmp_path,silent=True),config)
    store.review(r["call_id"],{"decisions":{"action":"not_applicable"},"notes":"resolved"})
    assert store.review(r["call_id"])["notes"]=="resolved"
    assert store.delete(r["call_id"])
    assert store.get(r["call_id"]) is None
    assert not __import__('pathlib').Path(r["artifacts"]["original"]).exists()


def test_wer_known_counts():
    m=word_errors("we will send a router","we send the router today")
    assert m["reference_words"]==5 and m["errors"]==3
    assert word_errors("Hello, WORLD!","hello world")["wer"]==0
    assert word_errors("hello world","")["deletions"]==2
    assert word_errors("","hello")["wer"] is None


def test_whole_recording_keeps_context_and_source_timestamps(config,monkeypatch):
    from types import SimpleNamespace as N
    from backend.pipeline import transcribe
    class FakeModel:
        def transcribe(self,*args,**kwargs):
            assert len(args[0])==16000*5
            assert kwargs["beam_size"]==5 and not kwargs["vad_filter"]
            words=[N(start=2.1,end=2.2,word="We" ,probability=.8),
                N(start=2.2,end=2.8,word="will send a router tomorrow.",probability=.8),
                N(start=2.9,end=3.5,word="That works for me.",probability=.8)]
            return iter([N(text="We will send a router tomorrow. That works for me.",
                no_speech_prob=.01,avg_logprob=-.2,start=2.1,end=3.5,words=words)]),None
    monkeypatch.setattr("backend.pipeline.load_model",lambda *args:FakeModel())
    segments=transcribe(np.ones(16000*5,np.float32),[{"start":2,"end":4}],config)
    assert len(segments)==2
    assert segments[0]["start"]==2.1 and segments[1]["end"]==3.5


def test_evaluation_requires_real_inputs(tmp_path,config):
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"recordings":[{"id":"x","split":"test","audio":"a.wav","reference":"a.txt"}]}))
    with pytest.raises(ValueError,match="verified reference"):
        run_evaluation(manifest,config,tmp_path/"eval")


def test_leakage_rejected(tmp_path,config):
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"recordings":[{"id":"a","group_id":"same","split":"development","audio":"a.wav"},
        {"id":"b","group_id":"same","split":"test","audio":"b.wav"}]}))
    with pytest.raises(ValueError,match="leakage"):
        run_evaluation(manifest,config,tmp_path/"eval")


def test_evaluation_aggregates_failed_call_and_writes_artifacts(tmp_path,config,monkeypatch):
    from backend.checklist import analyze
    # Simulated inference isolates report aggregation. Not measured ASR evidence.
    recordings=[]
    for name,text in (("good","we will send a router tomorrow"),("bad","we will send a router")):
        wav(tmp_path,name+".wav")
        (tmp_path/(name+".txt")).write_text(text)
        recordings.append({"id":name,"split":"validation","audio":name+".wav",
            "reference":name+".txt","reference_verified":True,"permission_basis":"synthetic unit fixture"})
    manifest=tmp_path/"manifest.json";manifest.write_text(json.dumps({"recordings":recordings}))
    def fake_process(path,selected):
        failed=path.stem=="bad"
        segments=[] if failed else [{"start":0,"end":1,"text":"we will send a router tomorrow"}]
        return {"call_id":path.stem+str(selected.enhancement),"filename":path.name,
            "status":"failed" if failed else "completed","transcript":" ".join(s["text"] for s in segments),
            "checklist":analyze(segments,1),"speech_segments":[],"config":selected.to_dict(),
            "artifacts":{"prepared":str(path)},"error":{"message":"simulated"} if failed else None,
            "metrics":{"processing_seconds":.1,"real_time_factor":.1}}
    monkeypatch.setattr("backend.evaluation.process_file",fake_process)
    target=tmp_path/"eval"
    summary=run_evaluation(manifest,config,target,"validation")
    assert summary["configurations"]["original"]["wer"]==pytest.approx(5/11)
    assert summary["configurations"]["enhanced"]["batch_counts"]["failed"]==1
    assert (target/"results.csv").exists() and (target/"speech_examples.png").exists()


def test_embedded_dataset_rejects_changed_audio(tmp_path,config):
    wav(tmp_path,"call.wav")
    record={"id":"call","audio":"call.wav","split":"test","permission_basis":"unit fixture",
        "reference_verified":True,"reference_text":"checked words","sha256":"wrong-hash",
        "labels":{k:"present" for k in ("action","timeframe","acknowledgement")}}
    manifest=tmp_path/"dataset.json";manifest.write_text(json.dumps({"recordings":[record]}))
    with pytest.raises(ValueError,match="changed"):
        run_evaluation(manifest,config,tmp_path/"evaluation")


def test_asr_discards_hallucinations_outside_detected_speech(config,monkeypatch):
    from types import SimpleNamespace as N
    from backend.pipeline import transcribe
    class FakeModel:
        def transcribe(self,*args,**kwargs):
            return iter([N(text="Invented silent ending.",start=4,end=5,no_speech_prob=.1,avg_logprob=-.2,words=[])]),None
    monkeypatch.setattr("backend.pipeline.load_model",lambda *args:FakeModel())
    assert transcribe(np.ones(16000*6,np.float32),[{"start":0,"end":2}],config)==[]


def test_batch_progress_reports_success_and_failure(tmp_path,config):
    seen=[]
    batch=process_batch([wav(tmp_path,silent=True),tmp_path/"missing.wav"],config,
        progress=lambda i,n,r:seen.append((i,n,r["status"])))
    assert seen==[(1,2,"no_speech"),(2,2,"failed")]
    assert len(batch["results"])==2

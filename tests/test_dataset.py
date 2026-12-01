import copy
import json
from pathlib import Path
import pytest
from backend import dataset
from backend.config import Config


@pytest.fixture
def prepared(tmp_path):
    root=tmp_path/"data";root.mkdir()
    path=root/"dataset.json"
    record={"id":"call_01","split":"development","audio":"audio/call_01.mp3","sha256":"example",
        "permission_basis":"unit fixture permission","reference_text":"We will send a router tomorrow.",
        "reference_origin":"recording_script_draft_unverified","reference_verified":False,
        "labels":{"action":"unlabelled","timeframe":"unlabelled","acknowledgement":"unlabelled"}}
    dataset.save({"schema_version":2,"recordings":[record],"evaluations":{}},path)
    return path,record


def test_draft_cannot_be_evaluated(prepared,tmp_path,monkeypatch):
    path,_=prepared
    monkeypatch.setattr("backend.evaluation.run_evaluation",lambda *a:pytest.fail("Must not run ASR/evaluation"))
    with pytest.raises(ValueError,match="checked transcript"):
        dataset.evaluate("development",Config(runtime=str(tmp_path/"runtime")),path)


def test_confirmation_is_required(prepared):
    path,_=prepared
    labels={"action":"present","timeframe":"present","acknowledgement":"absent"}
    with pytest.raises(ValueError,match="confirm"):
        dataset.save_review("call_01","reference",labels,"",False,path)
    assert not dataset.load(path)["recordings"][0]["reference_verified"]


def test_save_checked_reference_without_extra_files(prepared):
    path,_=prepared
    labels={"action":"present","timeframe":"present","acknowledgement":"absent"}
    dataset.save_review("call_01","Actual checked words",labels,"quiet room",True,path)
    record=dataset.load(path)["recordings"][0]
    assert dataset.review_ready(record)
    assert record["reference_text"]=="Actual checked words"
    assert record["reference_origin"]=="participant_listened_and_checked"
    assert not path.with_suffix(".tmp").exists()


def test_unlabelled_and_empty_refs_cannot_be_checked(prepared):
    path,record=prepared
    with pytest.raises(ValueError,match="all three"):
        dataset.save_review("call_01","words",record["labels"],"",True,path)
    with pytest.raises(ValueError,match="empty"):
        dataset.save_review("call_01","",{},"",True,path)


def test_ambiguity_needs_notes(prepared):
    path,_=prepared
    labels={"action":"present","timeframe":"not_applicable","acknowledgement":"ambiguous"}
    with pytest.raises(ValueError,match="Explain"):
        dataset.save_review("call_01","reference",labels,"",True,path)


def test_changed_reference_invalidates_old_scores(prepared):
    path,_=prepared
    data=dataset.load(path)
    data["evaluations"]["development"]={"reference_signature":dataset.signature(data,"development"),"pipeline_fingerprint":dataset.pipeline_fingerprint()}
    assert dataset.report_current(data,"development")
    data["recordings"][0]["reference_text"]="changed"
    assert not dataset.report_current(data,"development")


def test_backend_upgrade_invalidates_evaluation(prepared):
    path,_=prepared
    data=dataset.load(path)
    data["evaluations"]["development"]={"reference_signature":dataset.signature(data,"development"),
        "pipeline_fingerprint":"previous-backend"}
    assert not dataset.report_current(data,"development")


def test_validation_review_unfreezes_settings(prepared):
    path,_=prepared
    data=dataset.load(path);data["recordings"][0]["split"]="validation"
    data["frozen_settings"]={"model":"tiny.en"};data["frozen_validation_signature"]="old"
    dataset.save(data,path)
    dataset.save_review("call_01","checked",{k:"present" for k in ("action","timeframe","acknowledgement")},"",True,path)
    assert "frozen_settings" not in dataset.load(path)


def test_final_test_requires_validated_frozen_settings(prepared,tmp_path):
    path,_=prepared
    data=dataset.load(path);row=data["recordings"][0]
    row.update(split="test",reference_verified=True,labels={k:"present" for k in ("action","timeframe","acknowledgement")})
    dataset.save(data,path)
    with pytest.raises(ValueError,match="freeze"):
        dataset.evaluate("test",Config(runtime=str(tmp_path/"runtime")),path)


def test_paths_cannot_escape_data(prepared):
    path,_=prepared
    with pytest.raises(ValueError,match="inside"):
        dataset.recording_path({"audio":"../../other.wav"},path)


def test_freeze_uses_measured_settings_and_rejects_changed_sidebar(prepared):
    path,_=prepared
    data=dataset.load(path);data["recordings"][0]["split"]="validation"
    config=Config()
    data["evaluations"]["validation"]={"reference_signature":dataset.signature(data,"validation"),
        "pipeline_fingerprint":dataset.pipeline_fingerprint(),
        "configurations":{"original":{"config":config.to_dict()}}}
    dataset.save(data,path)
    with pytest.raises(ValueError,match="changed"):
        dataset.freeze_settings(Config(model="tiny.en"),path)
    dataset.freeze_settings(config,path)
    assert dataset.load(path)["frozen_settings"]["model"]=="base.en"


def test_report_does_not_invent_accuracy_for_drafts(prepared,tmp_path,monkeypatch):
    path,_=prepared
    (tmp_path/"docs").mkdir()
    original_config=Config
    monkeypatch.setattr(dataset,"ROOT",tmp_path)
    monkeypatch.setattr(dataset,"Config",lambda:original_config(runtime=str(tmp_path/"runtime")))
    report=dataset.export_report(path).read_text(encoding="utf-8")
    assert "No accuracy score is claimed" in report
    assert "1 development, 0 validation, 0 test" in report
    assert "0.00%" not in report


def test_report_includes_current_metrics_and_reviewed_errors(prepared,tmp_path,monkeypatch):
    path,_=prepared
    (tmp_path/"docs").mkdir()
    folder=tmp_path/"evaluation";folder.mkdir()
    (folder/"errors.json").write_text(json.dumps([{
        "id":"call_01","configuration":"original","reference":"send a router",
        "prediction":"send a writer","human_analysis":"A noun was substituted; inspect the audio."}]),encoding="utf-8")
    data=dataset.load(path)
    data["evaluations"]["test"]={"reference_signature":dataset.signature(data,"test"),
        "pipeline_fingerprint":dataset.pipeline_fingerprint(),
        "output_folder":str(folder),"configurations":{"original":{
            "wer":1/3,"mean_processing_seconds":2.5,"mean_rtf":.5,
            "batch_counts":{"completed":1,"failed":0},"checklist_on_asr":{"action":{
                "precision":1.,"recall":.5,"excluded_ambiguous_or_unlabelled":1}}}}}
    dataset.save(data,path)
    original_config=Config
    monkeypatch.setattr(dataset,"ROOT",tmp_path)
    monkeypatch.setattr(dataset,"Config",lambda:original_config(runtime=str(tmp_path/"runtime")))
    report=dataset.export_report(path).read_text(encoding="utf-8")
    assert "33.33%" in report and "100.00% | 50.00% | 1" in report
    assert "A noun was substituted" in report
    assert "Human-explained error examples: 1" in report

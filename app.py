"""Run with: python -m streamlit run app.py"""
import json
import io
import tempfile
from html import escape
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import streamlit as st
import soundfile as sf
from backend.config import Config
from backend.pipeline import process_batch, process_file, pipeline_fingerprint
from backend.checklist import analyze
from backend.storage import Store
from backend.audio import SUPPORTED_EXTENSIONS
from backend import dataset

st.set_page_config(page_title="Call Closure Auditor", page_icon="☎", layout="wide")
st.markdown('<style>'+Path(__file__).with_name('styles.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
st.markdown('''<div class="hero"><div class="eyebrow">YOUR CALLS. A CLEARER NEXT STEP.</div><h1>Call Closure Auditor</h1><p>Turn a recording into a readable transcript and review the closing plan with audio evidence.</p><div class="steps"><span>01 &nbsp; Add audio</span><span>02 &nbsp; Transcribe</span><span>03 &nbsp; Check the plan</span><span>04 &nbsp; Review evidence</span></div></div>''', unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="brand"><small>CALL REVIEW WORKSPACE</small>Call Closure Auditor</div><span class="local-pill">Audio stays on this computer</span>',unsafe_allow_html=True)
    st.divider()
    st.subheader("Audio settings")
    model = st.selectbox("Recognition model",["base.en","tiny.en"],format_func=lambda x:"Balanced · base.en" if x=="base.en" else "Quick · tiny.en",help="Balanced uses a larger local English model. Quick uses less time and may miss more words.")
    enhancement = st.toggle("Reduce background noise", value=False,help="Leave off for clear recordings. Try on for steady background noise and compare the transcript.")
    st.caption("English · CPU · local processing")
    with st.expander("Advanced settings"):
        fraction = st.slider("Closing region (% of final segments)", 10, 100, 30, step=10)
        st.caption("Two context segments are added before the selected closing region. Roles are not inferred.")
    st.divider()
    st.caption("Models can mishear words. Replay the evidence before deciding whether a call has a clear closing plan.")

config = Config(model=model, enhancement=enhancement, vad_method="silero", closing_fraction=fraction/100)
store = Store(config.runtime)
tab_upload, tab_dataset, tab_library = st.tabs(["Analyze calls", "Dataset & results", "Saved calls"])


def show_checklist(checklist, key, audio=None):
    statuses = {"detected": "Detected", "not_detected": "Not detected", "needs_review": "Needs review"}
    labels = {"action": "Next action", "timeframe": "Timeframe", "acknowledgement": "Acknowledgement-like statement"}
    columns = st.columns(3)
    for col, (name, item) in zip(columns, checklist["items"].items()):
        with col:
            st.markdown(f'<div class="finding {escape(item["status"])}"><h3>{labels[name]}</h3><span class="badge">{statuses[item["status"]]}</span><p>{escape(item["reason"])}</p></div>',unsafe_allow_html=True)
            for evidence in item["evidence"]:
                st.write('“'+evidence["text"]+'”')
                st.caption(f"{evidence['start']:.1f}s – {evidence['end']:.1f}s")
                if audio:
                    samples, sr = sf.read(audio)
                    start = max(0, int((evidence["start"]-.4)*sr))
                    end = min(len(samples), int((evidence["end"]+.4)*sr))
                    if end > start: st.audio(samples[start:end], sample_rate=sr)
    st.caption("Missing evidence is a useful result. A call can be processed successfully while its closing plan is incomplete. Speaker roles are not identified.")
    region = checklist["region"]
    st.caption(f"Analyzed region: {region['start']:.1f}s–{region['end']:.1f}s; {region['segments_analyzed']} transcript segments.")


def show_result(result, prefix, allow_review=True):
    st.subheader(result["filename"])
    st.caption(f"Call ID: {result['call_id']} • Status: {result['status']}")
    if result.get("pipeline_fingerprint") != pipeline_fingerprint():
        st.warning("This result used an earlier backend. Analyze it again to use the improved recognition and checklist.")
    if allow_review and result.get("artifacts",{}).get("original"):
        if st.button("Analyze again with current settings",key=prefix+"rerun"):
            with st.spinner("Transcribing with the selected local model..."):
                refreshed=process_file(result["artifacts"]["original"],config)
                refreshed["filename"]=result["filename"];store.save(refreshed)
            st.session_state["latest_ids"]=[refreshed["call_id"]]
            st.session_state["batch_counts"]={key:int(refreshed["status"]==key) for key in ("completed","failed","no_speech","no_transcript")}
            st.session_state["last_refreshed_id"]=refreshed["call_id"]
            st.rerun()
    if result["error"]: st.error(f"{result['error']['stage']}: {result['error']['message']}")
    for warning in result["warnings"]: st.caption(warning)
    a, b, c = st.columns(3)
    a.metric("Audio duration", f"{result['metadata'].get('duration_seconds',0):.1f}s")
    b.metric("Processing time", f"{result['metrics']['processing_seconds']:.1f}s")
    rtf = result["metrics"].get("real_time_factor")
    c.metric("Real-time factor", f"{rtf:.2f}" if rtf is not None else "—",help="Processing time divided by audio duration. 1.0 means processing took as long as the recording; this does not measure accuracy.")
    selected=result.get("config",{})
    st.caption(f"Model: {selected.get('model','unknown')} · Noise reduction: {'on' if selected.get('enhancement') else 'off'} · Processing complete does not mean every checklist item was detected.")
    artifacts = result["artifacts"]
    if artifacts.get("original"):
        st.caption("Original audio, decoded and prepared for browser playback")
        st.audio(artifacts.get("prepared", artifacts["original"]))
        with st.expander("Download original uploaded file"):
            st.download_button("Download original", Path(artifacts["original"]).read_bytes(),
                result["filename"], "application/octet-stream", key=prefix+"original")
    if artifacts.get("enhanced"):
        with st.expander("Listen to enhanced audio"): st.audio(artifacts["enhanced"])
    if result["checklist"]:
        show_checklist(result["checklist"], prefix, artifacts.get("prepared"))
        if st.checkbox("Review full transcript region", key=prefix+"_full"):
            show_checklist(analyze(result["transcript_segments"],1), prefix+"full", artifacts.get("prepared"))
    with st.expander("Read the transcript", expanded=True):
        st.caption("Yellow highlights mark words with low model confidence. This is a review hint, not an accuracy score.")
        for segment in result["transcript_segments"]:
            words=segment.get("words",[])
            text=' '.join(f'<mark class="uncertain">{escape(w["word"].strip())}</mark>' if w.get("probability",1)<.55 else escape(w["word"].strip()) for w in words) if words else escape(segment["text"])
            st.markdown(f'<div class="transcript-line"><span class="time">{segment["start"]:.1f}–{segment["end"]:.1f}s</span>{text}</div>',unsafe_allow_html=True)
    with st.expander("Transcript table / timestamps"):
        st.dataframe([{k:s[k] for k in ("start","end","text")} for s in result["transcript_segments"]], use_container_width=True)
    with st.expander("Speech activity timeline"):
        if artifacts.get("prepared"):
            import matplotlib.pyplot as plt
            samples, sr = sf.read(artifacts["prepared"])
            step = max(1,len(samples)//12000)
            fig, ax = plt.subplots(figsize=(10,2))
            ax.plot(np.arange(0,len(samples),step)/sr,samples[::step],lw=.5,color="#697c93")
            for region in result["speech_segments"]: ax.axvspan(region["start"],region["end"],color="#13b8a6",alpha=.3)
            ax.set_xlabel("Seconds — shaded regions are detected speech")
            st.pyplot(fig); plt.close(fig)
    st.download_button("Download analysis JSON", json.dumps(result,indent=2),
                       result["call_id"]+".json", "application/json", key=prefix+"download")
    if result["checklist"] and allow_review:
        with st.expander("Reviewer notes (separate from dataset reference checking)"):
            previous = store.review(result["call_id"])
            with st.form(prefix+"review"):
                decisions = {}
                choices = ["unreviewed", "present", "absent", "ambiguous", "not_applicable"]
                for field in result["checklist"]["items"]:
                    value = previous.get("decisions",{}).get(field,"unreviewed")
                    decisions[field] = st.selectbox(field,choices,index=choices.index(value))
                notes = st.text_area("Reason / review notes",value=previous.get("notes",""))
                if st.form_submit_button("Save review separately from prediction"):
                    if "not_applicable" in decisions.values() and not notes.strip():
                        st.error("Explain why the item is not applicable.")
                    else:
                        store.review(result["call_id"],{"decisions":decisions,"notes":notes,"reviewed_at":datetime.now(timezone.utc).isoformat()})
                        st.success("Human review saved. Machine predictions were preserved.")


with tab_upload:
    st.subheader("Start with a recording")
    st.caption("Add one or more English support calls. Each recording is processed and saved separately.")
    consent = st.checkbox("I have permission to process these recordings and understand that audio/transcripts will be stored locally.")
    files = st.file_uploader("WAV, FLAC, MP3, M4A, AAC, OGG, OPUS or WEBM • up to 10 minutes / 100 MB each", type=list(SUPPORTED_EXTENSIONS),accept_multiple_files=True)
    if st.button("Analyze recordings",type="primary",disabled=not (files and consent)):
        with tempfile.TemporaryDirectory() as temp:
            paths=[]
            for i, file in enumerate(files):
                folder=Path(temp)/str(i);folder.mkdir()
                path=folder/Path(file.name).name;path.write_bytes(file.getvalue());paths.append(path)
            progress=st.progress(0,text="Preparing your recordings...")
            with st.spinner("Processing locally. Longer recordings take more time. Your audio is not uploaded to a transcription service."):
                batch=process_batch(paths,config,progress=lambda i,n,r:progress.progress(i/n,text=f'{r["filename"]}: {i} of {n} processed'))
            st.session_state["latest_ids"]=[r["call_id"] for r in batch["results"]]
            st.session_state["batch_counts"]=batch["counts"]
    if "batch_counts" in st.session_state:
        counts=st.session_state["batch_counts"]
        for column,label,key in zip(st.columns(4),("Processed","Failed","No speech","No transcript"),("completed","failed","no_speech","no_transcript")):
            column.metric(label,counts[key])
        with st.expander("Batch details (JSON)"):st.json(counts)
    for i,call_id in enumerate(st.session_state.get("latest_ids",[])):
        result=store.get(call_id)
        if result:
            with st.expander(f"{result['filename']} · {result['status']}",expanded=True): show_result(result,f"upload{i}")

with tab_library:
    calls=store.list_calls()
    calls=[entry for entry in calls if not str((store.get(entry["call_id"]) or {}).get("data_origin","")).startswith("synthetic")]
    st.dataframe(calls,use_container_width=True)
    requested=st.text_input("Retrieve by call ID",value=st.session_state.get("last_refreshed_id",""))
    if requested:
        result=store.get(requested.strip())
        if result:
            show_result(result,"library")
            confirm=st.checkbox("Delete this call's stored audio, analysis, and human review")
            if st.button("Delete call",disabled=not confirm):
                store.delete(result["call_id"]);st.success("Local call artifacts deleted. External exports/backups are not affected.");st.rerun()
        else: st.warning("Call not found. Check the identifier.")

with tab_dataset:
    if not dataset.DATASET.exists():
        st.info("No prepared dataset found. Upload a call in Analyze calls to use the application.")
    else:
        data=dataset.load()
        all_rows=data["recordings"]
        checked=sum(dataset.review_ready(r) for r in all_rows)
        a,b,c=st.columns(3)
        a.metric("Your recordings",len(all_rows))
        b.metric("Human-checked",f"{checked}/{len(all_rows)}")
        c.metric("Dataset duration",f"{sum(r.get('metadata',{}).get('duration_seconds',0) for r in all_rows)/60:.1f} min")
        st.caption("One dataset file stores everything. You do not need to edit JSON or separate transcript files.")
        if st.session_state.pop("dataset_notice",None):st.success("Review saved. Your checked text and labels are now stored together.")
        split=st.selectbox("Dataset split",["development","validation","test"],key="dataset_split")
        rows=[r for r in all_rows if r["split"]==split]
        split_ready=bool(rows) and all(dataset.review_ready(r) for r in rows)
        st.dataframe([{"Recording":r["id"],"Seconds":r.get("metadata",{}).get("duration_seconds"),
                       "Reference":"Checked" if dataset.review_ready(r) else "Needs listening/review",
                       "Analysis":"Available" if r.get("latest_call_id") else "Not run"} for r in rows],use_container_width=True)
        ident=st.selectbox("Recording to review",[r["id"] for r in rows],key="dataset_recording")
        row=next(r for r in rows if r["id"]==ident)
        st.subheader("1. Listen and check the reference")
        from backend.audio import load_audio
        audio_samples,audio_meta,_=load_audio(dataset.recording_path(row),config)
        playback=io.BytesIO()
        sf.write(playback,audio_samples,config.sample_rate,format="WAV")
        st.audio(playback.getvalue(),format="audio/wav")
        st.caption(f"{ident} · {row['split']} · Reference origin: {row.get('reference_origin','unknown')}")
        if row.get("reference_verified"):
            st.success("This reference was marked checked by the participant. If you edit it, listen again before confirming.")
        else:
            st.warning("The prefilled text is a recording-script draft. Correct it against your actual recording. It is not verified automatically.")
        with st.form("reference_"+ident):
            text=st.text_area("Exact words actually spoken",value=row.get("reference_text",""),height=220)
            st.caption("Choose labels from the audio, not from the machine prediction. Present means relevant to the final plan; use not applicable when no future step is needed.")
            choices=list(dataset.LABELS)
            label_cols=st.columns(3)
            labels={}
            for column,field in zip(label_cols,("action","timeframe","acknowledgement")):
                value=row.get("labels",{}).get(field,"unlabelled")
                labels[field]=column.selectbox(field.title(),choices,index=choices.index(value))
            previous_notes=row.get("annotation_notes","")
            if previous_notes.startswith("Annotate what is actually") or previous_notes.startswith("Annotate what was actually"):
                previous_notes=""
            notes=st.text_area("Reason / recording conditions / ambiguous decisions",value=previous_notes)
            confirmed=st.checkbox("I listened to this recording, corrected the transcript, and checked all three labels.")
            if st.form_submit_button("Save checked reference",type="primary"):
                try:
                    dataset.save_review(ident,text,labels,notes,confirmed)
                    st.session_state["dataset_notice"]=True
                    st.rerun()
                except ValueError as exc:st.error(str(exc))
        st.subheader("2. Inspect machine analysis")
        frozen_current=bool(data.get("frozen_settings") and data.get("frozen_pipeline_fingerprint")==pipeline_fingerprint() and data.get("frozen_validation_signature")==dataset.signature(data,"validation"))
        test_locked=split=="test" and not (split_ready and frozen_current)
        if split=="test":st.info("Test recognition stays locked until all test references are checked and validation settings are frozen. Do not tune the system on final test errors.")
        if st.button("Analyze selected recording",disabled=test_locked):
            try:
                with st.spinner("Transcribing this recording..."):
                    selected_config=Config(**data["frozen_settings"],runtime=config.runtime) if split=="test" else config
                    dataset.analyze_record(ident,selected_config)
                st.rerun()
            except Exception as exc:st.error(str(exc))
        if st.button("Process this split",disabled=test_locked,help="Produces ASR predictions, not human reference labels."):
            progress=st.progress(0,text="Processing recordings...")
            try:
                with st.spinner("Running the local speech pipeline..."):
                    selected_config=Config(**data["frozen_settings"],runtime=config.runtime) if split=="test" else config
                    dataset.batch_preview((split,),selected_config,progress=lambda i,n,name:progress.progress(i/n,text=f"{name}: {i}/{n}"))
                st.rerun()
            except Exception as exc:st.error(str(exc))
        latest=store.get(row.get("latest_call_id",""))
        if latest:
            with st.expander("Show transcript, checklist and audio evidence"):
                show_result(latest,"dataset_"+ident,allow_review=False)
        st.subheader("3. Evaluate checked references")
        if not split_ready:st.info("Accuracy evaluation is locked until every recording in this split has a human-checked transcript and three labels.")
        evaluate_disabled=not split_ready or (split=="test" and not frozen_current)
        if st.button("Run original vs enhanced comparison",disabled=evaluate_disabled):
            try:
                with st.spinner("Comparing both configurations; this may take several minutes..."):
                    dataset.evaluate(split,config)
                st.rerun()
            except Exception as exc:st.error(str(exc))
        if split=="validation":
            if st.button("Freeze validated settings for final test",disabled=not dataset.report_current(data,"validation")):
                try:dataset.freeze_settings(config);st.success("Settings frozen. Review test references, then evaluate the test split.")
                except ValueError as exc:st.error(str(exc))
        if dataset.report_current(data,split):
            result=data["evaluations"][split]
            st.table([{"Configuration":name,"WER":f"{m['wer']*100:.2f}%" if m['wer'] is not None else "N/A",
                       "Mean seconds":round(m["mean_processing_seconds"],2),"Completed":m["batch_counts"]["completed"],
                       "Failed":m["batch_counts"]["failed"]} for name,m in result["configurations"].items()])
            feature_rows=[]
            for name,m in result["configurations"].items():
                for field,values in m["checklist_on_asr"].items():
                    feature_rows.append({"Configuration":name,"Item":field,
                        "Precision":round(values["precision"],3) if values["precision"] is not None else "N/A",
                        "Recall":round(values["recall"],3) if values["recall"] is not None else "N/A",
                        "Excluded gold":values["excluded_ambiguous_or_unlabelled"]})
            st.dataframe(feature_rows,use_container_width=True)
            folder=Path(result["output_folder"])
            if (folder/"speech_examples.png").exists():st.image(str(folder/"speech_examples.png"))
            if (folder/"results.csv").exists():st.download_button("Download measured results",(folder/"results.csv").read_bytes(),split+"_results.csv","text/csv")
            if (folder/"errors.json").exists():
                errors=json.loads((folder/"errors.json").read_text(encoding="utf-8"))
                if errors:
                    with st.expander("Explain actual errors for the report"):
                        st.caption(f"Human explanations: {sum(bool(e.get('human_analysis','').strip()) for e in errors)}. The course requires at least five actual error examples.")
                        chosen=st.selectbox("Error example",range(len(errors)),format_func=lambda i:f"{errors[i]['id']} / {errors[i]['configuration']}")
                        error=errors[chosen]
                        st.write("Checked reference:",error["reference"])
                        st.write("Prediction:",error["prediction"])
                        with st.form("error_"+split+str(chosen)):
                            explanation=st.text_area("What went wrong, possible cause, and improvement",value=error.get("human_analysis",""))
                            if st.form_submit_button("Save error explanation"):
                                errors[chosen]["human_analysis"]=explanation
                                (folder/"errors.json").write_text(json.dumps(errors,indent=2),encoding="utf-8")
                                st.success("Explanation saved.")
        elif data.get("evaluations",{}).get(split):
            st.warning("References or backend changed after evaluation. Rerun this split before using its old scores.")

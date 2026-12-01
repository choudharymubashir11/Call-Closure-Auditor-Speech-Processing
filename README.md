# Call Closure Auditor

**Speech Processing course project · Ch Mubashir · SAP ID 56892**

A local application that transcribes recorded English customer-service calls and reviews their closing plan. A supervisor can replay the audio, read timestamped evidence and check whether the conversation includes a next action, a timeframe and acknowledgement-like wording.

## Project documents

- [Final presentation — 10 slides](docs/Call_Closure_Auditor_Presentation.pptx)
- [Project proposal](docs/Project_Proposal.pdf)
- [Detailed technical report](docs/Project_Report.pdf)

## What it does

- Accepts WAV, FLAC, MP3, M4A, AAC, OGG, OPUS and WEBM recordings, up to 10 minutes and 100 MB per file.
- Prepares mono 16 kHz audio and offers optional background-noise reduction.
- Uses Silero VAD to identify speech and faster-whisper to produce an English transcript with timestamps.
- Checks the closing region for a next action, timeframe and acknowledgement-like statement.
- Shows **Detected**, **Needs review** or **Not detected**, together with matching words and audio evidence.
- Saves calls locally in SQLite and supports reviewer notes and JSON downloads.
- Provides human reference checking and evaluation tools for transcript and checklist accuracy.

This is **post-call review**. It does not listen to live calls or verify speaker identities, customer understanding or agent performance.

## Run on Windows

Python 3.13 is recommended; Python 3.11 or newer is required. Install Python with its command available in your terminal, then download and extract this repository or clone it with Git.

1. Double-click **Setup_Project.bat** to prepare the environment and install missing libraries.
2. Double-click **Run_Project.bat** and keep its terminal window open.
3. The browser opens when the application is ready. If it does not open, copy the printed **READY** address into your browser. The launcher selects an available local port between 8501 and 8510.

An internet connection is needed for dependency installation and the first download of a selected model. After the models are cached, recognition and call storage run on the local computer. No paid API key, Node.js, PHP or GPU is required.

For a manual Windows installation:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On another operating system, use the equivalent virtual-environment Python path, such as `.venv/bin/python`. The double-click launchers target Windows.

## Use the application

1. Open **Analyze calls** and confirm permission to process the recording.
2. Select **Balanced — base.en** or **Quick — tiny.en**. Keep noise reduction off for clear audio; compare both settings when needed.
3. Upload audio and select **Analyze recordings**.
4. Read the transcript, replay uncertain words and inspect each closing finding.
5. Use **Saved calls** to reopen a result or add reviewer notes.

Successful processing does not mean all checklist items must be detected. A missing timeframe can be a correct finding. Low-confidence word highlighting is a review aid, not an accuracy score.

## How the backend works

```text
Recording
    → validation and mono 16 kHz preparation
    → optional noise reduction
    → speech detection with Silero VAD
    → English transcription with faster-whisper
    → closing-check rules and timestamped evidence
    → Streamlit results and local SQLite storage
```

The default recognizer is the pretrained Whisper `base.en` model, with `tiny.en` as a quicker alternative. CPU/int8 inference and word timestamps are used. The whole recording is supplied to recognition to retain context; the output is filtered against detected speech regions.

The checklist inspects the final 30% of transcript segments plus two context segments. It considers the order of action, timing and reply evidence. Provisional steps, vague statements and rejection may need human review. This part is implemented with explainable Python rules rather than a separately trained classifier.

**The project does not train or fine-tune Whisper or Silero on the recorded dataset.** Recordings support development, validation and evaluation.

## Dataset and human checking

The course dataset contains 24 English scripted role-play recordings, with one person recording both roles: 6 development calls, 6 validation calls and 12 held-out test calls.

Recordings, reference transcripts, local databases, downloaded models and saved-call audio are excluded from this repository. Upload permitted audio in **Analyze calls** to use the application. The **Dataset & results** tab requires the separately retained local `data/dataset.json` and its corresponding `data/audio/` recordings.

Human checking means listening to a recording, correcting its reference transcript, confirming the expected checklist labels and saving that review. It does not retrain the models. Final accuracy requires checked references, validation settings to be frozen and evaluation on the held-out test split. Software test results should not be presented as recognition accuracy.

## Repository structure

| File or folder | Purpose |
| --- | --- |
| `app.py` | Streamlit frontend and review workflow |
| `styles.css` | Layout, colours and subtle animations |
| `launcher.py` | Setup checks, server readiness, free port and browser opening |
| `Setup_Project.bat` / `Run_Project.bat` | Windows setup and start buttons |
| `backend/audio.py` | Audio decoding, validation, resampling, enhancement and VAD |
| `backend/pipeline.py` | Recognition, timestamps, confidence hints and batch processing |
| `backend/checklist.py` | Closing-region selection and evidence rules |
| `backend/storage.py` | SQLite saved calls and reviewer notes |
| `backend/dataset.py` | Reference review, dataset status and evaluation gates |
| `backend/evaluation.py` | Word error rate, checklist metrics, timing and VAD plots |
| `backend/model_info.json` | Model revisions and checksums |
| `backend/demo.json` | Text examples for checklist behaviour |
| `tests/` | Automated application and backend tests |
| `docs/` | Final PPTX, proposal and technical report |
| `requirements.txt` | Pinned dependency versions |

The application creates `runtime/` automatically. Private `data/` files and generated runtime files stay outside version control.

## Validation and troubleshooting

The prepared repository passes 73 automated tests. These check software behaviour; transcript and checklist accuracy require separate evaluation against checked references.

```powershell
python launcher.py check
.\.venv\Scripts\python.exe -m pytest -q
```

If setup reports missing packages, rerun **Setup_Project.bat**. If the web page does not open, use the printed **READY** URL and inspect `runtime/server.log`. Keep the launcher terminal open while using the application. Reanalyze saved calls when changing the model, processing settings or backend.

Noise, accents, overlapping speech and unfamiliar wording can reduce recognition or rule coverage. Review the evidence before drawing conclusions. The report explains the implemented behaviour and the remaining evaluation work.

## Main software and model references

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Whisper base.en conversion](https://huggingface.co/Systran/faster-whisper-base.en)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [noisereduce](https://github.com/timsainb/noisereduce)
- [Streamlit](https://docs.streamlit.io/)
- [PyAV](https://pyav.org/docs/stable/)

Third-party libraries and model weights retain their respective licenses. Model weights are downloaded separately and are not bundled in this repository.

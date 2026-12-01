"""Real codec round trips; these are tones, not recognition-accuracy examples."""
from fractions import Fraction
import av
import numpy as np
import pytest
from dataclasses import replace
from backend.audio import load_audio, AudioError
from backend.config import Config
from backend.pipeline import process_file


FORMATS=[("mp3","mp3","libmp3lame"),("m4a","mp4","aac"),
         ("aac","adts","aac"),("ogg","ogg","libopus"),
         ("opus","ogg","libopus"),("webm","webm","libopus")]


def encode(path, container_format, codec, silent=False, stereo=False):
    sr=48000
    y=np.zeros(sr,np.float32) if silent else (.15*np.sin(2*np.pi*220*np.arange(sr)/sr)).astype(np.float32)
    channels=np.stack([y,-y]) if stereo else y[None,:]
    with av.open(str(path),"w",format=container_format) as output:
        stream=output.add_stream(codec,rate=sr)
        stream.layout="stereo" if stereo else "mono"
        for offset in range(0,sr,1024):
            frame=av.AudioFrame.from_ndarray(channels[:,offset:offset+1024].copy(),format="fltp",layout=stream.layout.name)
            frame.sample_rate=sr;frame.pts=offset;frame.time_base=Fraction(1,sr)
            for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode(None):output.mux(packet)
    return path


@pytest.mark.parametrize("extension,container,codec",FORMATS)
def test_real_encoded_formats_decode(tmp_path,extension,container,codec):
    path=encode(tmp_path/("recording."+extension),container,codec)
    data,meta,silent=load_audio(path,Config())
    assert not silent and data.ndim==1 and data.dtype==np.float32
    assert .9<=len(data)/16000<=1.1
    assert meta["source_sample_rate"]==48000
    assert meta["source_channels"]==1 and meta["decoder"]=="PyAV"
    assert np.isfinite(data).all()


@pytest.mark.parametrize("extension,container,codec",FORMATS)
def test_corrupt_compressed_input_reports_decode_error(tmp_path,extension,container,codec):
    path=tmp_path/("bad."+extension);path.write_bytes(b"not a recording")
    with pytest.raises(AudioError,match="decode"):
        load_audio(path,Config())


def test_m4a_duration_limit_and_stereo_safeguard(tmp_path):
    path=encode(tmp_path/"stereo.m4a","mp4","aac",stereo=True)
    data,meta,silent=load_audio(path,Config())
    assert not silent and meta["source_channels"]==2
    assert "safeguard" in meta["channel_strategy"]
    with pytest.raises(AudioError,match="seconds"):
        load_audio(path,replace(Config(),max_duration=.5))


def test_compressed_silence_skips_recognition(tmp_path,monkeypatch):
    path=encode(tmp_path/"silent.mp3","mp3","libmp3lame",silent=True)
    monkeypatch.setattr("backend.pipeline.transcribe",lambda *args:pytest.fail("ASR must not run"))
    result=process_file(path,Config(runtime=str(tmp_path/"runtime")))
    assert result["status"]=="no_speech" and result["transcript"]==""
    assert result["artifacts"]["original"].endswith(".mp3")
    assert result["artifacts"]["prepared"].endswith(".wav")


def test_compressed_file_runs_through_pipeline(tmp_path,monkeypatch):
    path=encode(tmp_path/"call.m4a","mp4","aac")
    monkeypatch.setattr("backend.pipeline.detect_speech",lambda *args:[{"start":0,"end":1}])
    monkeypatch.setattr("backend.pipeline.transcribe",lambda *args:[{"start":0,"end":1,"text":"We will send a router tomorrow."}])
    result=process_file(path,Config(runtime=str(tmp_path/"runtime")))
    assert result["status"]=="completed"
    assert result["checklist"]["items"]["action"]["status"]=="detected"


def test_video_without_audio_is_rejected(tmp_path):
    path=tmp_path/"no_audio.m4a"
    with av.open(str(path),"w",format="mp4") as output:
        stream=output.add_stream("mpeg4",rate=1);stream.width=16;stream.height=16;stream.pix_fmt="yuv420p"
        frame=av.VideoFrame.from_ndarray(np.zeros((16,16,3),np.uint8),format="rgb24")
        for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode(None):output.mux(packet)
    with pytest.raises(AudioError,match="exactly one audio"):
        load_audio(path,Config())

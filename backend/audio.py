"""Validation and DSP. All timestamps remain on the original time axis."""
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SUPPORTED_EXTENSIONS = ("wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "webm")


class AudioError(ValueError):
    pass


def _decode_compressed(path, config):
    """Decode locally using PyAV's bundled codecs; bound memory by resampling frames."""
    import av
    try:
        with av.open(str(path)) as container:
            streams = list(container.streams.audio)
            if len(streams) != 1:
                raise AudioError("Recording must contain exactly one audio track.")
            stream = streams[0]
            source_rate = stream.codec_context.sample_rate
            channels = len(stream.codec_context.layout.channels)
            if not source_rate or not 8000 <= source_rate <= 96000:
                raise AudioError("Supported source sample rates are 8 kHz through 96 kHz.")
            if channels not in {1, 2}:
                raise AudioError("Only mono and stereo recordings are supported.")
            if stream.duration is not None and stream.time_base is not None:
                if float(stream.duration * stream.time_base) > config.max_duration + .1:
                    raise AudioError(f"Recording must be 0.2 to {config.max_duration:g} seconds long.")
            converter = av.AudioResampler(format="fltp", layout="mono" if channels == 1 else "stereo",
                                          rate=config.sample_rate)
            chunks, total = [], 0
            def append(frame):
                nonlocal total
                total += frame.samples
                if total > round(config.max_duration * config.sample_rate):
                    raise AudioError(f"Recording exceeds {config.max_duration:g} seconds after decoding.")
                chunks.append(frame.to_ndarray().T.copy())
            for frame in container.decode(stream):
                if frame.sample_rate != source_rate or len(frame.layout.channels) != channels:
                    raise AudioError("Audio format changes inside the recording; export a consistent audio file.")
                for converted in converter.resample(frame): append(converted)
            for converted in converter.resample(None): append(converted)
            if not chunks:
                raise AudioError("Recording contains no decodable audio samples.")
            return np.concatenate(chunks, axis=0), config.sample_rate, {
                "source_sample_rate": source_rate, "source_channels": channels,
                "format": container.format.name.upper(), "codec": stream.codec_context.name,
                "decoder": "PyAV", "video_ignored": bool(container.streams.video)}
    except AudioError:
        raise
    except (av.error.FFmpegError, ValueError, OSError, EOFError) as exc:
        raise AudioError("Cannot decode this recording; it may be corrupt or use an unsupported codec.") from exc


def load_audio(path, config):
    path = Path(path)
    if path.suffix.lower().lstrip(".") not in SUPPORTED_EXTENSIONS:
        raise AudioError("Unsupported file. Use " + ", ".join(SUPPORTED_EXTENSIONS).upper() + ". Renaming does not convert audio.")
    if not path.is_file() or path.stat().st_size == 0:
        raise AudioError("File is missing or empty.")
    if path.stat().st_size > config.max_bytes:
        raise AudioError("File exceeds the 100 MB input limit.")
    if path.suffix.lower() in {".wav", ".flac"}:
        try:
            info = sf.info(str(path))
        except (RuntimeError, ValueError, OSError) as exc:
            raise AudioError("Cannot decode this audio; it may be corrupt.") from exc
        if info.format not in {"WAV", "WAVEX", "FLAC"}:
            raise AudioError("File content is not a supported WAV/FLAC recording.")
        if not 8000 <= info.samplerate <= 96000:
            raise AudioError("Supported source sample rates are 8 kHz through 96 kHz.")
        if info.channels not in {1, 2}:
            raise AudioError("Only mono and stereo recordings are supported.")
        if not .2 <= info.frames / info.samplerate <= config.max_duration:
            raise AudioError(f"Recording must be 0.2 to {config.max_duration:g} seconds long.")
        try:
            samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
        except (RuntimeError, ValueError, OSError) as exc:
            raise AudioError("Audio decoding failed.") from exc
        source = {"source_sample_rate": sr, "source_channels": info.channels,
                  "format": info.format, "decoder": "SoundFile"}
    else:
        samples, sr, source = _decode_compressed(path, config)
    duration = len(samples) / sr
    if duration < 0.2 or duration > config.max_duration:
        raise AudioError(f"Recording must be 0.2 to {config.max_duration:g} seconds long.")
    if not np.isfinite(samples).all():
        raise AudioError("Audio contains invalid numerical samples.")
    if float(np.max(np.abs(samples))) > 10:
        raise AudioError("Audio amplitudes are invalid or far outside the supported normalized range.")
    # Select the louder channel when stereo phase cancellation would erase speech.
    mono = samples.mean(axis=1)
    channel_rms = np.sqrt(np.mean(samples ** 2, axis=0))
    mono_rms = float(np.sqrt(np.mean(mono ** 2)))
    channel_strategy = "mono" if source["source_channels"] == 1 else "stereo mean"
    if source["source_channels"] == 2 and mono_rms < 0.15 * float(channel_rms.max()):
        mono = samples[:, int(channel_rms.argmax())]
        channel_strategy = "louder channel (phase-cancellation safeguard)"
    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    meta = {**source, "duration_seconds": duration,
            "rms": rms, "peak": peak,
            "clipped_sample_fraction": float(np.mean(np.abs(samples) >= .999)),
            "channel_strategy": channel_strategy, "internal_sample_rate": config.sample_rate}
    # Do not boost near-silence into apparently usable speech.
    if rms < 1e-5:
        return np.zeros(round(duration * config.sample_rate), np.float32), meta, True
    if sr != config.sample_rate:
        divisor = math.gcd(sr, config.sample_rate)
        mono = resample_poly(mono, config.sample_rate // divisor, sr // divisor)
    # Peak attenuation only: never amplify quiet background noise.
    mono = mono / max(1.0, float(np.max(np.abs(mono))) / .98)
    return np.ascontiguousarray(mono, dtype=np.float32), meta, False


def enhance(samples, sr):
    import noisereduce as nr
    result = nr.reduce_noise(y=samples, sr=sr, stationary=False, prop_decrease=.65)
    return np.asarray(np.clip(result, -1, 1), dtype=np.float32)


def energy_vad(samples, sr):
    """Simple baseline, not a reliable speech classifier in environmental noise."""
    frame = int(.03 * sr)
    rms = np.array([np.sqrt(np.mean(samples[i:i + frame] ** 2))
                    for i in range(0, len(samples), frame)])
    threshold = max(.003, float(np.percentile(rms, 20)) * 2)
    regions = []
    for i, value in enumerate(rms):
        if value > threshold:
            start, end = max(0, i * .03 - .1), min(len(samples) / sr, (i + 1) * .03 + .1)
            if regions and start - regions[-1]["end"] <= .25:
                regions[-1]["end"] = end
            else:
                regions.append({"start": start, "end": end})
    return [r for r in regions if r["end"] - r["start"] >= .15]


def detect_speech(samples, sr, method="silero"):
    if method == "energy":
        return energy_vad(samples, sr)
    # faster-whisper bundles Silero's ONNX VAD, avoiding a separate PyTorch runtime.
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    raw = get_speech_timestamps(samples, vad_options=VadOptions(
        threshold=.5, min_speech_duration_ms=150, min_silence_duration_ms=400,
        speech_pad_ms=150), sampling_rate=sr)
    return [{"start": r["start"] / sr, "end": r["end"] / sr} for r in raw]

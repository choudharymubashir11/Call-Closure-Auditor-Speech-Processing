from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    model: str = "base.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    enhancement: bool = False
    vad_method: str = "silero"
    closing_fraction: float = 0.30
    max_duration: float = 600.0
    max_bytes: int = 100 * 1024 * 1024
    sample_rate: int = 16000
    runtime: str = str(ROOT / "runtime")

    def __post_init__(self):
        if not 0 < self.closing_fraction <= 1:
            raise ValueError("closing_fraction must be between 0 and 1.")
        if self.sample_rate != 16000:
            raise ValueError("This pipeline uses a fixed 16000 Hz internal sample rate.")
        if self.vad_method not in {"silero", "energy"}:
            raise ValueError("vad_method must be silero or energy.")

    def to_dict(self):
        return asdict(self)

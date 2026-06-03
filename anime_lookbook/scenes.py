import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

from .config import FALLBACK_INTERVAL, MAX_SCENES, MIN_SCENES, Scene

_PTS_RE = re.compile(r"pts_time:([0-9]+\.?[0-9]*)")


def parse_scene_timestamps(metadata_text: str) -> list[float]:
    """Extract pts_time values (seconds) from ffmpeg metadata=print output."""
    return [float(m) for m in _PTS_RE.findall(metadata_text)]


def _even_timestamps(total: float, interval: float) -> list[float]:
    out, t = [], 0.0
    while t < total:
        out.append(round(t, 4))
        t += interval
    return out or [0.0]


def choose_timestamps(detected: list[float], total: float,
                      interval: float = FALLBACK_INTERVAL) -> list[float]:
    """Return scene start timestamps, ensuring 0.0 first.

    If the detected scene count is outside [MIN_SCENES, MAX_SCENES],
    fall back to even spacing every `interval` seconds.
    """
    ts = sorted(set(round(t, 4) for t in detected))
    if ts and ts[0] != 0.0:
        ts = [0.0] + ts
    elif not ts:
        ts = [0.0]
    if not (MIN_SCENES <= len(ts) <= MAX_SCENES):
        return _even_timestamps(total, interval)
    return ts


def build_scenes(timestamps: list[float], total: float) -> list[Scene]:
    scenes = []
    for i, t in enumerate(timestamps):
        nxt = timestamps[i + 1] if i + 1 < len(timestamps) else total
        duration = round(nxt - t, 4)
        frame_path = f"frames/scene_{i + 1:02d}_t{t}s.jpg"
        scenes.append(Scene(index=i + 1, t_start=t, duration=duration,
                            frame_path=frame_path))
    return scenes


def save_scenes(scenes: list[Scene], path: Path) -> None:
    Path(path).write_text(json.dumps([asdict(s) for s in scenes], indent=2),
                          encoding="utf-8")


def load_scenes(path: Path) -> list[Scene]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Scene(**d) for d in data]


def _ffprobe_duration(video: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(video)
    ], text=True)
    return float(out.strip())


def detect_scenes(video: Path, threshold: float, work: Path) -> list[Scene]:
    """Run ffmpeg scene detection, return Scene list (timestamps + durations)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "scenes_raw.txt"
    # ffmpeg metadata=print appends; start clean
    if raw.exists():
        raw.unlink()
    subprocess.run([
        "ffmpeg", "-hide_banner", "-i", str(video),
        "-filter:v", f"select='gt(scene,{threshold})',metadata=print:file={raw.as_posix()}",
        "-an", "-f", "null", "-"
    ], check=True)
    total = _ffprobe_duration(video)
    detected = parse_scene_timestamps(raw.read_text(encoding="utf-8")) if raw.exists() else []
    timestamps = choose_timestamps(detected, total, FALLBACK_INTERVAL)
    return build_scenes(timestamps, total)


def extract_frames(video: Path, scenes: list[Scene], work: Path) -> None:
    """Extract one high-quality JPG per scene into work/frames/."""
    frames_dir = Path(work) / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for s in scenes:
        out = Path(work) / s.frame_path
        subprocess.run([
            "ffmpeg", "-hide_banner", "-y", "-ss", str(s.t_start),
            "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out)
        ], check=True)

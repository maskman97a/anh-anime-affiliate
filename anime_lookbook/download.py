import json
import subprocess
from pathlib import Path
from .config import run_dir


def download_short(url: str) -> tuple[Path, str]:
    """Download a YouTube Short. Returns (source_mp4_path, video_id)."""
    info = json.loads(subprocess.check_output(
        ["yt-dlp", "-J", "--no-warnings", url], text=True))
    video_id = info["id"]
    work = run_dir(video_id)
    work.mkdir(parents=True, exist_ok=True)
    source = work / "source.mp4"
    if not source.exists():
        subprocess.run([
            "yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4",
            "-o", str(source), url
        ], check=True)
    return source, video_id

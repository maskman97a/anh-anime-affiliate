import subprocess
from pathlib import Path
from .config import Scene


def build_concat_list(scenes: list[Scene], base: str) -> str:
    """Build ffmpeg concat-demuxer list content. The last image is repeated
    (without a trailing duration) so it shows for its full duration."""
    if not scenes:
        return ""
    lines = []
    for s in scenes:
        lines.append(f"file '{base}/{s.frame_path}'")
        lines.append(f"duration {s.duration}")
    lines.append(f"file '{base}/{scenes[-1].frame_path}'")
    return "\n".join(lines) + "\n"


def _source_resolution(video: Path) -> tuple[int, int]:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(video)
    ], text=True).strip()
    w, h = out.split("x")
    return int(w), int(h)


def build_video(scenes: list[Scene], work: Path, source: Path,
                out_path: Path, resolution: str | None = None) -> Path:
    """Assemble anime slideshow with per-scene durations, then mux original audio."""
    work = Path(work)
    if resolution:
        w, h = (int(x) for x in resolution.lower().split("x"))
    else:
        w, h = _source_resolution(source)

    list_file = work / "concat.txt"
    list_file.write_text(build_concat_list(scenes, base=work.resolve().as_posix()),
                         encoding="utf-8")

    slideshow = work / "slideshow.mp4"
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p")
    subprocess.run([
        "ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0",
        "-i", str(list_file), "-vf", vf, "-r", "30", str(slideshow)
    ], check=True)

    subprocess.run([
        "ffmpeg", "-hide_banner", "-y", "-i", str(slideshow), "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-c:a", "aac",
        "-shortest", str(out_path)
    ], check=True)
    return out_path

import os
import shutil
import subprocess
import time
from pathlib import Path

from gradio_client import Client, handle_file

from .config import (Scene, ANIME_SPACE, DEFAULT_PROMPT, ANIME_STEPS,
                     ANIME_GUIDANCE, MAX_IMAGE_PX)


def resolve_token() -> str | None:
    """HF token from env HF_TOKEN, else from a gitignored .hf_token file."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    f = Path(".hf_token")
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def _result_path(result):
    img = result[0] if isinstance(result, (list, tuple)) else result
    if isinstance(img, dict):
        return img.get("path") or img.get("url")
    return img


def _downscaled(src: Path, work: Path) -> Path:
    """Cap the long side to MAX_IMAGE_PX (never upscales) into a temp jpg."""
    tmp = Path(work) / "anime" / "_tmp_in.jpg"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
        "-vf",
        f"scale='min({MAX_IMAGE_PX},iw)':'min({MAX_IMAGE_PX},ih)':force_original_aspect_ratio=decrease",
        str(tmp),
    ], check=True)
    return tmp


def convert_frames(scenes: list[Scene], work: Path, prompt: str = DEFAULT_PROMPT,
                   steps: int = ANIME_STEPS, max_retries: int = 3) -> list[Scene]:
    """Convert each frame to anime via FLUX.1-Kontext-Dev, saving work/anime/scene_NN.png
    as it goes. Frames that fail all retries are skipped (logged) and dropped from the
    returned list. Each returned Scene has frame_path rewritten to its anime PNG."""
    work = Path(work)
    anime_dir = work / "anime"
    anime_dir.mkdir(parents=True, exist_ok=True)
    client = Client(ANIME_SPACE, token=resolve_token(), httpx_kwargs={"timeout": 300})
    ok: list[Scene] = []
    for s in scenes:
        out = anime_dir / f"scene_{s.index:02d}.png"
        if out.exists():
            s.frame_path = str(out.relative_to(work)).replace("\\", "/")
            ok.append(s)
            continue
        src = work / s.frame_path
        for attempt in range(1, max_retries + 1):
            try:
                small = _downscaled(src, work)
                result = client.predict(
                    input_image=handle_file(str(small)),
                    prompt=prompt,
                    seed=0,
                    randomize_seed=True,
                    guidance_scale=ANIME_GUIDANCE,
                    steps=steps,
                    api_name="/infer",
                )
                shutil.copy(_result_path(result), out)
                s.frame_path = str(out.relative_to(work)).replace("\\", "/")
                ok.append(s)
                print(f"[anime] scene {s.index} OK")
                break
            except Exception as e:  # retry on any transient failure
                print(f"[anime] scene {s.index} attempt {attempt} failed: {e}")
                if attempt == max_retries:
                    print(f"[anime] scene {s.index} SKIPPED after {max_retries} tries")
                else:
                    time.sleep(5 * attempt)
    return ok

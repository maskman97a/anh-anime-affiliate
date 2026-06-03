from dataclasses import dataclass
from pathlib import Path

ANIME_SPACE = "mcp-tools/FLUX.1-Kontext-Dev"   # chosen engine (free, ZeroGPU) — see scripts/spike_kontext.py
DEFAULT_SCENE_THRESHOLD = 0.3
DEFAULT_PROMPT = (
    "Turn this photo into a 2D anime illustration with clean cel shading and anime "
    "art style, big expressive eyes, keep the exact same outfit, hairstyle, pose and "
    "full body, plain white background"
)
ANIME_STEPS = 20
ANIME_GUIDANCE = 2.5
MAX_IMAGE_PX = 1024  # downscale long side before sending to the anime API (avoids upload timeout)
FALLBACK_INTERVAL = 2.5
MIN_SCENES = 2
MAX_SCENES = 40


@dataclass
class Scene:
    index: int
    t_start: float
    duration: float
    frame_path: str = ""


def run_dir(video_id: str) -> Path:
    return Path("runs") / video_id

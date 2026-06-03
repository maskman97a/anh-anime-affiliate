from pathlib import Path
from .config import run_dir, DEFAULT_SCENE_THRESHOLD, DEFAULT_PROMPT
from .download import download_short
from .scenes import detect_scenes, extract_frames, save_scenes
from .assemble import build_video


def run(url: str, threshold: float = DEFAULT_SCENE_THRESHOLD,
        prompt: str = DEFAULT_PROMPT, resolution: str | None = None,
        engine: str = "animegan", anime_style: str = "paprika") -> Path:
    print(f"[1/4] Downloading {url}")
    source, video_id = download_short(url)
    work = run_dir(video_id)

    print("[2/4] Detecting scenes + extracting frames")
    scenes = detect_scenes(source, threshold, work)
    extract_frames(source, scenes, work)
    save_scenes(scenes, work / "scenes.json")
    print(f"      {len(scenes)} scenes")

    print(f"[3/4] Converting frames to anime (engine={engine})")
    if engine == "flux":
        from .anime import convert_frames  # cloud FLUX Kontext (HF ZeroGPU, quota-limited)
        scenes = convert_frames(scenes, work, prompt=prompt)
    else:
        from .animegan import convert_frames  # local AnimeGAN (CPU, free + unlimited)
        scenes = convert_frames(scenes, work, style=anime_style)
    if not scenes:
        raise RuntimeError("All anime conversions failed — aborting.")

    print("[4/4] Assembling video")
    tag = engine if engine == "flux" else f"{engine}_{anime_style}"
    out = work / f"anime_lookbook_{video_id}_{tag}.mp4"
    build_video(scenes, work, source, out, resolution=resolution)
    print(f"DONE -> {out}")
    return out

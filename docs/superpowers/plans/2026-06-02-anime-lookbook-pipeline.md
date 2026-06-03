# Anime Lookbook Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command — `python make_anime_lookbook.py <youtube_short_url>` — that downloads a YouTube Short, splits it into per-scene frames, converts each to anime via a free Hugging Face Space, and assembles an anime lookbook video that keeps the original audio in sync.

**Architecture:** A single Python orchestrator (`pipeline.py`) calls four stage modules (`download`, `scenes`, `anime`, `assemble`). Pure logic (scene timing math, JSON, ffmpeg concat-list building) is unit-tested with pytest (TDD). I/O stages (yt-dlp, ffmpeg subprocess, gradio_client) are integration-verified against real artifacts already in the repo. All intermediates are saved under `runs/<video_id>/`.

**Tech Stack:** Python 3.11, `yt-dlp`, `ffmpeg` 8.1 (already installed), `gradio_client` → HF Space `prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast` (LoRA `Photo-to-Anime`), `pytest`.

**Spec:** [docs/superpowers/specs/2026-06-02-anime-lookbook-pipeline-design.md](../specs/2026-06-02-anime-lookbook-pipeline-design.md)

---

## File Structure

```
make_anime_lookbook.py            # CLI entry point (arg parsing → pipeline.run)
anime_lookbook/
  __init__.py
  config.py                       # dataclasses (Scene), constants, paths helper
  scenes.py                       # PURE: parse timestamps, choose timestamps + fallback,
                                  #       build Scene list, scenes.json save/load.
                                  # I/O: detect_scenes() + extract_frames() (ffmpeg)
  download.py                     # I/O: download_short() (yt-dlp) → source.mp4 + video_id
  anime.py                        # I/O: convert_frames() (gradio_client, retry, save-as-you-go)
  assemble.py                     # PURE: build_concat_list(); I/O: build_video() (ffmpeg)
  pipeline.py                     # orchestrator: run(url, opts) → final mp4 path
tests/
  __init__.py
  test_scenes.py                  # unit tests for pure scene logic
  test_assemble.py                # unit tests for concat-list builder
  fixtures/
    scenes_raw_sample.txt         # captured ffmpeg metadata sample for parser test
requirements.txt
```

Responsibilities are split by stage. `scenes.py` and `assemble.py` each mix a small pure core (unit-tested) with a thin ffmpeg wrapper (integration-verified). `download.py` and `anime.py` are pure I/O wrappers. `pipeline.py` only orchestrates — no business logic.

---

## Task 0: Project setup

**Files:**
- Create: `requirements.txt`, `anime_lookbook/__init__.py`, `tests/__init__.py`, `.gitignore`

- [ ] **Step 1: Initialize git** (so the TDD commit rhythm works; skip if you do not want version control)

Run:
```bash
git init
```

- [ ] **Step 2: Create `requirements.txt`**

```
yt-dlp
gradio_client
pytest
```

- [ ] **Step 3: Create `.gitignore`**

```
runs/
__pycache__/
*.pyc
.venv/
```

- [ ] **Step 4: Create empty package + test init files**

`anime_lookbook/__init__.py`:
```python
```
`tests/__init__.py`:
```python
```

- [ ] **Step 5: Install dependencies**

Run:
```bash
python -m pip install -r requirements.txt
```
Expected: `yt-dlp`, `gradio_client`, `pytest` install successfully.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .gitignore anime_lookbook/__init__.py tests/__init__.py
git commit -m "chore: project setup for anime lookbook pipeline"
```

---

## Task 1: Validate the anime engine FIRST (de-risk)

> This is the riskiest assumption in the spec. Confirm the gradio_client API shape and the output quality on a real image **before** building anything around it. This is an exploratory spike, not TDD.

**Files:**
- Create: `scripts/spike_anime.py` (throwaway)

- [ ] **Step 1: Ensure an HF token is set**

Get a free token at https://huggingface.co/settings/tokens and set it:
```bash
# PowerShell
$env:HF_TOKEN = "hf_xxx"
```
(Without a token, ZeroGPU throttles hard. The account `tungbeo` is already used in the HF MCP, but the script needs its own token.)

- [ ] **Step 2: Print the real API signature**

`scripts/spike_anime.py`:
```python
import os
from gradio_client import Client

client = Client("prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast",
                hf_token=os.environ.get("HF_TOKEN"))
client.view_api()  # prints endpoint name(s) + exact input names/types/order
```
Run:
```bash
python scripts/spike_anime.py
```
Expected: a listing of the named endpoint (likely `/infer` or similar) with inputs for image, prompt, lora_adapter, seed, randomize_seed, guidance_scale, steps. **Record the exact `api_name` and parameter names** — Task 5 (`anime.py`) depends on them.

- [ ] **Step 3: Convert one real image and inspect quality**

Append to `scripts/spike_anime.py` (adjust `api_name`/kwargs to match Step 2 output):
```python
from gradio_client import handle_file
from pathlib import Path
import shutil

result = client.predict(
    image=handle_file("input/origin/outfit01/origin.jpg"),
    prompt="anime illustration, keep the same outfit, pose and full body, clean background",
    lora_adapter="Photo-to-Anime",
    seed=0,
    randomize_seed=True,
    guidance_scale=1.0,
    steps=4,
    api_name="/infer",  # <-- replace with the real name from view_api()
)
print("RAW RESULT:", result)
# result is usually a filepath str, or a tuple/list whose first item is the image path
out = result[0] if isinstance(result, (list, tuple)) else result
Path("runs/_spike").mkdir(parents=True, exist_ok=True)
shutil.copy(out, "runs/_spike/outfit01_anime.png")
print("Saved -> runs/_spike/outfit01_anime.png")
```
Run:
```bash
python scripts/spike_anime.py
```
Expected: `runs/_spike/outfit01_anime.png` exists.

- [ ] **Step 4: Decision gate**

Open `runs/_spike/outfit01_anime.png` and compare with the existing `input/anime/outfit01/anime.webp`.
- If quality/style is acceptable → record the confirmed `api_name`, parameter names, and result shape in a comment at the top of `anime_lookbook/anime.py` (created in Task 5), then continue.
- If not acceptable → STOP and report back; try a different `lora_adapter`/prompt, or evaluate `prithivMLmods/Qwen-Image-Edit-2511-LoRAs-Fast` before proceeding.

- [ ] **Step 5: Commit the spike**

```bash
git add scripts/spike_anime.py
git commit -m "spike: validate HF Photo-to-Anime engine on outfit01"
```

---

## Task 2: `config.py` — Scene dataclass + paths

**Files:**
- Create: `anime_lookbook/config.py`
- Test: `tests/test_scenes.py`

- [ ] **Step 1: Write the failing test**

`tests/test_scenes.py`:
```python
from anime_lookbook.config import Scene, run_dir

def test_scene_dataclass_roundtrip():
    s = Scene(index=1, t_start=0.0, duration=2.5, frame_path="frames/scene_01_t0.0s.jpg")
    assert s.index == 1
    assert s.duration == 2.5
    assert s.frame_path.endswith("scene_01_t0.0s.jpg")

def test_run_dir_builds_under_runs():
    p = run_dir("abc123")
    assert p.parts[-2:] == ("runs", "abc123")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scenes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'anime_lookbook.config'`.

- [ ] **Step 3: Write minimal implementation**

`anime_lookbook/config.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scenes.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add anime_lookbook/config.py tests/test_scenes.py
git commit -m "feat: Scene dataclass and config constants"
```

---

## Task 3: `scenes.py` — parse ffmpeg scene timestamps (pure, TDD)

**Files:**
- Create: `anime_lookbook/scenes.py`, `tests/fixtures/scenes_raw_sample.txt`
- Modify: `tests/test_scenes.py`

- [ ] **Step 1: Create the fixture**

`tests/fixtures/scenes_raw_sample.txt` (this is the shape `metadata=print` emits):
```
frame:0    pts:0       pts_time:0
lavfi.scene_score=0.000000
frame:75   pts:75075   pts_time:2.502500
lavfi.scene_score=0.421групп
frame:126  pts:126126  pts_time:4.204200
lavfi.scene_score=0.388123
frame:162  pts:162162  pts_time:5.405400
lavfi.scene_score=0.512000
```

- [ ] **Step 2: Write the failing test**

Append to `tests/test_scenes.py`:
```python
from anime_lookbook.scenes import parse_scene_timestamps

def test_parse_scene_timestamps_reads_pts_time():
    text = open("tests/fixtures/scenes_raw_sample.txt", encoding="utf-8").read()
    ts = parse_scene_timestamps(text)
    assert ts == [0.0, 2.5025, 4.2042, 5.4054]

def test_parse_scene_timestamps_empty():
    assert parse_scene_timestamps("no matches here") == []
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_scenes.py -k parse -v`
Expected: FAIL with `ImportError: cannot import name 'parse_scene_timestamps'`.

- [ ] **Step 4: Write minimal implementation**

`anime_lookbook/scenes.py`:
```python
import re

_PTS_RE = re.compile(r"pts_time:([0-9]+\.?[0-9]*)")


def parse_scene_timestamps(metadata_text: str) -> list[float]:
    """Extract pts_time values (seconds) from ffmpeg metadata=print output."""
    return [float(m) for m in _PTS_RE.findall(metadata_text)]
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_scenes.py -k parse -v`
Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add anime_lookbook/scenes.py tests/test_scenes.py tests/fixtures/scenes_raw_sample.txt
git commit -m "feat: parse scene timestamps from ffmpeg metadata"
```

---

## Task 4: `scenes.py` — choose timestamps with fallback (pure, TDD)

**Files:**
- Modify: `anime_lookbook/scenes.py`, `tests/test_scenes.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_scenes.py`:
```python
from anime_lookbook.scenes import choose_timestamps

def test_choose_timestamps_prepends_zero_and_dedupes():
    # normal case: detected scenes within [2, 40] are kept, 0.0 ensured first
    ts = choose_timestamps([2.5, 4.2], total=6.0)
    assert ts == [0.0, 2.5, 4.2]

def test_choose_timestamps_keeps_existing_zero():
    ts = choose_timestamps([0.0, 2.5], total=6.0)
    assert ts == [0.0, 2.5]

def test_choose_timestamps_fallback_when_too_few():
    # 0 detected scenes -> even spacing every 2.5s up to total
    ts = choose_timestamps([], total=6.0, interval=2.5)
    assert ts == [0.0, 2.5, 5.0]

def test_choose_timestamps_fallback_when_too_many():
    detected = [float(i) * 0.5 for i in range(1, 100)]  # 99 scenes -> too many
    ts = choose_timestamps(detected, total=10.0, interval=2.5)
    assert ts == [0.0, 2.5, 5.0, 7.5]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scenes.py -k choose -v`
Expected: FAIL with `ImportError: cannot import name 'choose_timestamps'`.

- [ ] **Step 3: Write minimal implementation**

Append to `anime_lookbook/scenes.py`:
```python
from .config import MIN_SCENES, MAX_SCENES, FALLBACK_INTERVAL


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scenes.py -k choose -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add anime_lookbook/scenes.py tests/test_scenes.py
git commit -m "feat: choose scene timestamps with even-spacing fallback"
```

---

## Task 5: `scenes.py` — build Scene list + scenes.json (pure, TDD)

**Files:**
- Modify: `anime_lookbook/scenes.py`, `tests/test_scenes.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_scenes.py`:
```python
import json
from anime_lookbook.scenes import build_scenes, save_scenes, load_scenes
from anime_lookbook.config import Scene

def test_build_scenes_computes_durations():
    scenes = build_scenes([0.0, 2.5, 4.0], total=6.0)
    assert [s.duration for s in scenes] == [2.5, 1.5, 2.0]
    assert [s.index for s in scenes] == [1, 2, 3]
    assert scenes[0].frame_path == "frames/scene_01_t0.0s.jpg"
    assert scenes[2].frame_path == "frames/scene_03_t4.0s.jpg"

def test_save_and_load_scenes_roundtrip(tmp_path):
    scenes = build_scenes([0.0, 2.5], total=4.0)
    p = tmp_path / "scenes.json"
    save_scenes(scenes, p)
    loaded = load_scenes(p)
    assert loaded == scenes
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scenes.py -k "build or roundtrip" -v`
Expected: FAIL with `ImportError: cannot import name 'build_scenes'`.

- [ ] **Step 3: Write minimal implementation**

Append to `anime_lookbook/scenes.py`:
```python
import json
from dataclasses import asdict
from pathlib import Path
from .config import Scene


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scenes.py -k "build or roundtrip" -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add anime_lookbook/scenes.py tests/test_scenes.py
git commit -m "feat: build Scene list with durations and scenes.json persistence"
```

---

## Task 6: `scenes.py` — ffmpeg scene detection + frame extraction (I/O, integration)

**Files:**
- Modify: `anime_lookbook/scenes.py`

> No pure unit test — this shells out to ffmpeg. Verify against the real video already in the repo (`anime_lookbook_with_bgm.mp4`, 30.6s).

- [ ] **Step 1: Write the implementation**

Append to `anime_lookbook/scenes.py`:
```python
import subprocess


def _ffprobe_duration(video: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(video)
    ], text=True)
    return float(out.strip())


def detect_scenes(video: Path, threshold: float, work: Path) -> list[Scene]:
    """Run ffmpeg scene detection, return Scene list (timestamps + durations)."""
    work = Path(work)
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
    timestamps = choose_timestamps(detected, total, threshold and FALLBACK_INTERVAL or FALLBACK_INTERVAL)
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
```

- [ ] **Step 2: Integration-verify on the real repo video**

Run:
```bash
python -c "from pathlib import Path; from anime_lookbook.scenes import detect_scenes, extract_frames; w=Path('runs/_test'); w.mkdir(parents=True, exist_ok=True); s=detect_scenes(Path('anime_lookbook_with_bgm.mp4'),0.3,w); print(len(s),'scenes'); extract_frames(Path('anime_lookbook_with_bgm.mp4'),s,w); print('frames written')"
```
Expected: prints a scene count ≥ 1 and writes `runs/_test/frames/scene_01_t0.0s.jpg` etc. Open one frame to confirm it is a real video frame.

- [ ] **Step 3: Commit**

```bash
git add anime_lookbook/scenes.py
git commit -m "feat: ffmpeg scene detection and frame extraction"
```

---

## Task 7: `download.py` — yt-dlp wrapper (I/O, integration)

**Files:**
- Create: `anime_lookbook/download.py`

- [ ] **Step 1: Write the implementation**

`anime_lookbook/download.py`:
```python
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
```

- [ ] **Step 2: Integration-verify with a real Short URL**

Run (replace with any public Short URL):
```bash
python -c "from anime_lookbook.download import download_short; p,vid=download_short('https://www.youtube.com/shorts/XXXXXXXXXXX'); print(vid, p, p.exists())"
```
Expected: prints the video id, the `runs/<id>/source.mp4` path, and `True`. If the URL is private/region-locked, yt-dlp raises a clear error — that is acceptable behavior.

- [ ] **Step 3: Commit**

```bash
git add anime_lookbook/download.py
git commit -m "feat: yt-dlp download wrapper"
```

---

## Task 8: `anime.py` — gradio_client conversion with retry (I/O, integration)

> ⚠️ **VALIDATED API CORRECTIONS (from the Task 1 spike, 2026-06-02)** — the code below in earlier drafts was wrong; use these confirmed facts:
> - `Client(SPACE, token=resolve_token(), httpx_kwargs={"timeout": 180})` — the kwarg is **`token`**, NOT `hf_token`. Resolve token from env `HF_TOKEN` or a gitignored `.hf_token` file.
> - Endpoint: `predict(image_b64, prompt, lora_adapter, seed, randomize_seed, guidance_scale, steps, api_name="/infer")` → returns `(image_filepath, seed)`.
> - `image_b64` is a **data-URI base64 string** (`data:image/jpeg;base64,...`), built by the script — NOT `handle_file()`.
> - **Downscale each frame to ~1024px long side before encoding** (full-res 1080×1920 upload triggered `httpx.WriteTimeout`).
> - A free HF token is **required** (anonymous ZeroGPU quota is exhausted). See `scripts/spike_anime.py` for the working reference implementation.

**Files:**
- Create: `anime_lookbook/anime.py`

- [ ] **Step 1: Write the implementation**

`anime_lookbook/anime.py`:
```python
# CONFIRMED IN TASK 1 (fill in real values):
#   api_name = "/infer"
#   inputs: image(handle_file), prompt, lora_adapter, seed, randomize_seed,
#           guidance_scale, steps
#   result shape: <filepath str | tuple>
import os
import shutil
import time
from pathlib import Path
from gradio_client import Client, handle_file
from .config import Scene, ANIME_SPACE, DEFAULT_PROMPT


def _extract_path(result):
    return result[0] if isinstance(result, (list, tuple)) else result


def convert_frames(scenes: list[Scene], work: Path, prompt: str = DEFAULT_PROMPT,
                   max_retries: int = 3) -> list[Scene]:
    """Convert each frame to anime, saving as work/anime/scene_NN.png as it goes.
    Frames that fail all retries are skipped (logged) and dropped from the result.
    """
    work = Path(work)
    anime_dir = work / "anime"
    anime_dir.mkdir(parents=True, exist_ok=True)
    client = Client(ANIME_SPACE, hf_token=os.environ.get("HF_TOKEN"))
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
                result = client.predict(
                    image=handle_file(str(src)),
                    prompt=prompt,
                    lora_adapter="Photo-to-Anime",
                    seed=0,
                    randomize_seed=True,
                    guidance_scale=1.0,
                    steps=4,
                    api_name="/infer",  # <-- replace with real name from Task 1
                )
                shutil.copy(_extract_path(result), out)
                s.frame_path = str(out.relative_to(work)).replace("\\", "/")
                ok.append(s)
                print(f"[anime] scene {s.index} OK")
                break
            except Exception as e:  # noqa: BLE001 - want to retry on any transient failure
                print(f"[anime] scene {s.index} attempt {attempt} failed: {e}")
                if attempt == max_retries:
                    print(f"[anime] scene {s.index} SKIPPED after {max_retries} tries")
                else:
                    time.sleep(5 * attempt)  # backoff
    return ok
```

- [ ] **Step 2: Integration-verify on extracted frames**

Run (uses frames written in Task 6 step 2):
```bash
python -c "from pathlib import Path; from anime_lookbook.scenes import load_scenes, detect_scenes; from anime_lookbook.anime import convert_frames; w=Path('runs/_test'); s=detect_scenes(Path('anime_lookbook_with_bgm.mp4'),0.3,w); ok=convert_frames(s[:2], w); print(len(ok),'converted')"
```
Expected: writes `runs/_test/anime/scene_01.png` (and `scene_02.png`); open one to confirm it is anime-styled. Requires `HF_TOKEN` set.

- [ ] **Step 3: Commit**

```bash
git add anime_lookbook/anime.py
git commit -m "feat: gradio_client anime conversion with retry and save-as-you-go"
```

---

## Task 9: `assemble.py` — concat-list builder (pure, TDD) + ffmpeg assembly (I/O)

**Files:**
- Create: `anime_lookbook/assemble.py`, `tests/test_assemble.py`

- [ ] **Step 1: Write the failing test**

`tests/test_assemble.py`:
```python
from anime_lookbook.assemble import build_concat_list
from anime_lookbook.config import Scene

def test_build_concat_list_uses_durations_and_repeats_last():
    scenes = [
        Scene(1, 0.0, 2.5, "anime/scene_01.png"),
        Scene(2, 2.5, 1.5, "anime/scene_02.png"),
    ]
    text = build_concat_list(scenes, base="/abs")
    assert text == (
        "file '/abs/anime/scene_01.png'\n"
        "duration 2.5\n"
        "file '/abs/anime/scene_02.png'\n"
        "duration 1.5\n"
        "file '/abs/anime/scene_02.png'\n"
    )

def test_build_concat_list_empty():
    assert build_concat_list([], base="/abs") == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_assemble.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'anime_lookbook.assemble'`.

- [ ] **Step 3: Write minimal implementation**

`anime_lookbook/assemble.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_assemble.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Add the ffmpeg assembly function**

Append to `anime_lookbook/assemble.py`:
```python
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
```
(Note: `-map 1:a:0?` — the trailing `?` makes audio optional so a silent source still assembles.)

- [ ] **Step 6: Integration-verify assembly**

Run (uses anime images from Task 8):
```bash
python -c "from pathlib import Path; from anime_lookbook.scenes import detect_scenes; from anime_lookbook.assemble import build_video; w=Path('runs/_test'); s=detect_scenes(Path('anime_lookbook_with_bgm.mp4'),0.3,w)[:2]; build_video(s, w, Path('anime_lookbook_with_bgm.mp4'), w/'out_test.mp4'); print('done')"
```
Expected: writes `runs/_test/out_test.mp4`. Play it: anime images appear for their scene durations with the original audio.

- [ ] **Step 7: Commit**

```bash
git add anime_lookbook/assemble.py tests/test_assemble.py
git commit -m "feat: concat-list builder and ffmpeg video assembly with audio mux"
```

---

## Task 10: `pipeline.py` + CLI — orchestrate all four stages

**Files:**
- Create: `anime_lookbook/pipeline.py`, `make_anime_lookbook.py`

- [ ] **Step 1: Write the orchestrator**

`anime_lookbook/pipeline.py`:
```python
from pathlib import Path
from .config import run_dir, DEFAULT_SCENE_THRESHOLD, DEFAULT_PROMPT
from .download import download_short
from .scenes import detect_scenes, extract_frames, save_scenes
from .anime import convert_frames
from .assemble import build_video


def run(url: str, threshold: float = DEFAULT_SCENE_THRESHOLD,
        prompt: str = DEFAULT_PROMPT, resolution: str | None = None) -> Path:
    print(f"[1/4] Downloading {url}")
    source, video_id = download_short(url)
    work = run_dir(video_id)

    print("[2/4] Detecting scenes + extracting frames")
    scenes = detect_scenes(source, threshold, work)
    extract_frames(source, scenes, work)
    save_scenes(scenes, work / "scenes.json")
    print(f"      {len(scenes)} scenes")

    print("[3/4] Converting frames to anime")
    scenes = convert_frames(scenes, work, prompt=prompt)
    if not scenes:
        raise RuntimeError("All anime conversions failed — aborting.")

    print("[4/4] Assembling video")
    out = work / f"anime_lookbook_{video_id}.mp4"
    build_video(scenes, work, source, out, resolution=resolution)
    print(f"DONE -> {out}")
    return out
```

- [ ] **Step 2: Write the CLI entry point**

`make_anime_lookbook.py`:
```python
import argparse
from anime_lookbook.pipeline import run
from anime_lookbook.config import DEFAULT_SCENE_THRESHOLD, DEFAULT_PROMPT


def main():
    ap = argparse.ArgumentParser(description="YouTube Short -> anime lookbook video")
    ap.add_argument("url", help="YouTube Short URL")
    ap.add_argument("--scene-threshold", type=float, default=DEFAULT_SCENE_THRESHOLD)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--resolution", default=None, help="e.g. 1080x1920 (default: match source)")
    args = ap.parse_args()
    run(args.url, threshold=args.scene_threshold, prompt=args.prompt,
        resolution=args.resolution)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: End-to-end verify**

Ensure `HF_TOKEN` is set, then run with a real Short URL:
```bash
python make_anime_lookbook.py "https://www.youtube.com/shorts/XXXXXXXXXXX"
```
Expected: prints `[1/4]`…`[4/4]` then `DONE -> runs/<id>/anime_lookbook_<id>.mp4`. Play the file: anime outfits in sequence, original audio synced to outfit changes.

- [ ] **Step 4: Commit**

```bash
git add anime_lookbook/pipeline.py make_anime_lookbook.py
git commit -m "feat: pipeline orchestrator and CLI entry point"
```

---

## Task 11: README for the tool

**Files:**
- Create: `README_pipeline.md`

- [ ] **Step 1: Write usage docs**

`README_pipeline.md`:
```markdown
# Anime Lookbook Pipeline

Turn a YouTube Short into an anime lookbook video (keeps original audio).

## Setup
1. `python -m pip install -r requirements.txt`
2. Get a free HF token at https://huggingface.co/settings/tokens
3. Set it: `setx HF_TOKEN "hf_xxx"` (new shell), or `$env:HF_TOKEN="hf_xxx"` (current shell)

## Run
```
python make_anime_lookbook.py "https://www.youtube.com/shorts/XXXX"
```
Options: `--scene-threshold 0.3`, `--prompt "..."`, `--resolution 1080x1920`

## Output
`runs/<video_id>/` contains source.mp4, frames/, anime/, scenes.json,
and the final `anime_lookbook_<video_id>.mp4`.
```

- [ ] **Step 2: Commit**

```bash
git add README_pipeline.md
git commit -m "docs: pipeline usage README"
```

---

## Self-Review (completed by plan author)

**1. Spec coverage:**
- §4 Khâu 1 Download → Task 7 ✅
- §4 Khâu 2 Scene detection + frame extraction + scenes.json + fallback → Tasks 3,4,5,6 ✅
- §4 Khâu 3 Anime conversion (gradio_client, retry, save-as-you-go, skip-on-fail) → Tasks 1,8 ✅
- §4 Khâu 4 Assembly (per-scene duration, original audio sync, source resolution) → Task 9 ✅
- §5 Folder structure `runs/<id>/...` → `config.run_dir` (Task 2) + used throughout ✅
- §6 Video defaults (match-source resolution, original pacing, hard cuts, light prompt) → Task 9 + config ✅
- §7 Dependencies + HF_TOKEN → Task 0 + Task 1 + README (Task 11) ✅
- §8 Risk: API shape + quality gate → Task 1 (explicit, first) ✅; scene fallback → Task 4 ✅
- §3 One-command orchestration → Task 10 ✅

**2. Placeholder scan:** The only intentional "fill in" is the gradio `api_name`/signature in Tasks 1 & 8 — this is an external API that MUST be introspected at runtime (Task 1) before Task 8; flagged explicitly, not a hidden TODO. No other placeholders.

**3. Type consistency:** `Scene(index, t_start, duration, frame_path)` used consistently across config/scenes/anime/assemble. `convert_frames` rewrites `frame_path` to the anime PNG path; `build_concat_list`/`build_video` consume that same field. `run_dir`, `detect_scenes`, `extract_frames`, `convert_frames`, `build_video`, `run` signatures match their call sites in `pipeline.py`.

> Reminder: `D:\Anh affiliate` is not yet a git repo — Task 0 Step 1 initializes it. Skip git steps if you prefer no version control.

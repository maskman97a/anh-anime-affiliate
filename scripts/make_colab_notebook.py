"""Generate anime_lookbook_colab.ipynb — runs the whole pipeline on Colab's free GPU.

The anime engine (FLUX.1-Kontext-dev) runs locally on the Colab T4 via diffusers
with 4-bit quantization, so it is NOT limited by HF ZeroGPU's daily quota.
"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None,
                  "metadata": {}, "outputs": [], "source": text})


md("""# 🎬 Anime Lookbook — Colab (GPU free)

Biến **YouTube Short → video anime** (giữ nhạc gốc), chạy trên **GPU free của Colab**
nên KHÔNG vướng giới hạn quota ZeroGPU (~5 phút/ngày).

### Cách dùng
1. Bật GPU: menu **Runtime → Change runtime type → T4 GPU → Save**.
2. **Runtime → Run all** (hoặc chạy lần lượt từng cell bằng Shift+Enter).
3. Nhập **HF token** (cell đăng nhập) và **URL Short** (cell Cấu hình).
4. Cuối cùng video hiện ra ngay trong notebook và tự tải về máy.

### ⚠️ Lần đầu cần làm 1 lần
- Vào https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev và bấm **Agree** (model có license).
- Dùng đúng HF token của bạn (loại Read) ở cell đăng nhập bên dưới.

> Lần đầu sẽ tải model (~vài GB) + dựng pipeline → mất vài phút. Mỗi ảnh anime ~1–3 phút trên T4.
> Ảnh đã tạo được lưu lại, chạy lại cùng URL sẽ bỏ qua ảnh đã có.""")

code("""# 1) Cài thư viện
!pip -q install -U diffusers transformers accelerate bitsandbytes sentencepiece protobuf yt-dlp
!apt-get -qq install -y ffmpeg > /dev/null
print("✅ deps OK")""")

code("""# 2) Kiểm tra GPU
import torch
assert torch.cuda.is_available(), "Chưa bật GPU! Runtime → Change runtime type → T4 GPU"
print("✅ GPU:", torch.cuda.get_device_name(0))""")

code("""# 3) Đăng nhập Hugging Face (để tải model gated FLUX.1-Kontext-dev)
from huggingface_hub import login
from getpass import getpass
login(getpass("Dán HF token (không hiện ra): ").strip())
print("✅ Đã đăng nhập HF.")""")

md("""## ⚙️ Cấu hình""")

code('''# 4) Cấu hình — sửa URL ở đây
YOUTUBE_URL = "https://www.youtube.com/shorts/XXXXXXXXXXX"  #@param {type:"string"}
SCENE_THRESHOLD = 0.3   #@param {type:"number"}
STEPS = 20              #@param {type:"integer"}
PROMPT = "Turn this photo into a 2D anime illustration with clean cel shading and anime art style, big expressive eyes, keep the exact same outfit, hairstyle, pose and full body, plain white background"  #@param {type:"string"}

import os
WORK = "/content/runs"
os.makedirs(WORK, exist_ok=True)
print("✅ Cấu hình xong")''')

code('''# 5) Tải video + tách cảnh + xuất frame (ffmpeg/yt-dlp — không cần GPU)
import json, re, subprocess
from pathlib import Path

def _run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)

def download_short(url, work):
    info = json.loads(_run(["yt-dlp", "-J", "--no-warnings", url]).stdout)
    vid = info["id"]
    d = Path(work) / vid
    d.mkdir(parents=True, exist_ok=True)
    src = d / "source.mp4"
    if not src.exists():
        _run(["yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "-o", str(src), url])
    return src, vid, d

_PTS = re.compile(r"pts_time:([0-9]+\\.?[0-9]*)")

def _duration(v):
    return float(_run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                       "-of", "csv=p=0", str(v)]).stdout)

def detect_scenes(v, thr, d):
    raw = Path(d) / "scenes_raw.txt"
    if raw.exists():
        raw.unlink()
    subprocess.run(["ffmpeg", "-hide_banner", "-i", str(v), "-filter:v",
                    f"select='gt(scene,{thr})',metadata=print:file={raw.as_posix()}",
                    "-an", "-f", "null", "-"], check=True, capture_output=True)
    total = _duration(v)
    found = _PTS.findall(raw.read_text() if raw.exists() else "")
    ts = sorted(set(round(float(x), 4) for x in found))
    if not ts or ts[0] != 0.0:
        ts = [0.0] + ts
    if not (2 <= len(ts) <= 40):   # fallback: even spacing every 2.5s
        ts, t = [], 0.0
        while t < total:
            ts.append(round(t, 4)); t += 2.5
        ts = ts or [0.0]
    scenes = []
    for i, t in enumerate(ts):
        nxt = ts[i + 1] if i + 1 < len(ts) else total
        scenes.append({"index": i + 1, "t": t, "dur": round(nxt - t, 4)})
    return scenes, total

def extract_frames(v, scenes, d):
    fr = Path(d) / "frames"; fr.mkdir(exist_ok=True)
    for s in scenes:
        out = fr / f"scene_{s['index']:02d}.jpg"
        subprocess.run(["ffmpeg", "-hide_banner", "-y", "-ss", str(s["t"]), "-i", str(v),
                        "-frames:v", "1", "-q:v", "2", str(out)], check=True, capture_output=True)
        s["frame"] = str(out)

SRC, VID, WORKDIR = download_short(YOUTUBE_URL, WORK)
SCENES, TOTAL = detect_scenes(SRC, SCENE_THRESHOLD, WORKDIR)
extract_frames(SRC, SCENES, WORKDIR)
print(f"✅ video_id={VID}  cảnh={len(SCENES)}  dài={TOTAL:.1f}s")''')

code('''# 6) Tải model anime FLUX.1-Kontext-dev (4-bit, vừa GPU T4 16GB)
import torch
from diffusers import FluxKontextPipeline, FluxTransformer2DModel
from diffusers import BitsAndBytesConfig as DiffBnB
from transformers import T5EncoderModel
from transformers import BitsAndBytesConfig as TfBnB

REPO = "black-forest-labs/FLUX.1-Kontext-dev"
dtype = torch.float16  # T4 dùng fp16

print("⏳ Đang tải model (lần đầu mất vài phút)...")
transformer = FluxTransformer2DModel.from_pretrained(
    REPO, subfolder="transformer",
    quantization_config=DiffBnB(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=dtype),
    torch_dtype=dtype)
text_encoder_2 = T5EncoderModel.from_pretrained(
    REPO, subfolder="text_encoder_2",
    quantization_config=TfBnB(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=dtype),
    torch_dtype=dtype)
pipe = FluxKontextPipeline.from_pretrained(
    REPO, transformer=transformer, text_encoder_2=text_encoder_2, torch_dtype=dtype)
pipe.enable_model_cpu_offload()   # tiết kiệm VRAM cho T4
print("✅ Model sẵn sàng")''')

code('''# 7) Chuyển từng frame sang anime (lưu ngay, bỏ qua ảnh đã có → chạy lại được)
from PIL import Image
anime_dir = Path(WORKDIR) / "anime"; anime_dir.mkdir(exist_ok=True)
MAX_PX = 1024

for s in SCENES:
    out = anime_dir / f"scene_{s['index']:02d}.png"
    if out.exists():
        s["anime"] = str(out); print(f"scene {s['index']} (đã có)"); continue
    img = Image.open(s["frame"]).convert("RGB")
    img.thumbnail((MAX_PX, MAX_PX))   # giảm cạnh dài về <=1024, không phóng to
    result = pipe(image=img, prompt=PROMPT,
                  num_inference_steps=int(STEPS), guidance_scale=2.5).images[0]
    result.save(out); s["anime"] = str(out)
    print(f"✅ scene {s['index']} xong")
print("✅ Xong toàn bộ anime")''')

code('''# 8) Ghép video (giữ nhịp gốc + nhạc gốc) → hiển thị + tải về
done = [s for s in SCENES if "anime" in s]
assert done, "Chưa có ảnh anime nào!"

concat = Path(WORKDIR) / "concat.txt"
lines = []
for s in done:
    lines.append(f"file '{s['anime']}'")
    lines.append(f"duration {s['dur']}")
lines.append(f"file '{done[-1]['anime']}'")   # lặp ảnh cuối cho concat demuxer
concat.write_text("\\n".join(lines) + "\\n")

res = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height", "-of", "csv=p=0:s=x", str(SRC)]).stdout.strip()
w, h = res.split("x")

slide = Path(WORKDIR) / "slideshow.mp4"
subprocess.run(["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
    "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
           f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p",
    "-r", "30", str(slide)], check=True, capture_output=True)

final = Path(WORKDIR) / f"anime_lookbook_{VID}.mp4"
subprocess.run(["ffmpeg", "-hide_banner", "-y", "-i", str(slide), "-i", str(SRC),
    "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-c:a", "aac",
    "-shortest", str(final)], check=True, capture_output=True)
print("✅ DONE ->", final)

from IPython.display import Video, display
display(Video(str(final), embed=True, width=360))
from google.colab import files
files.download(str(final))''')

nb = {
    "cells": [
        {**c, "source": c["source"].splitlines(keepends=True)} for c in CELLS
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = Path("anime_lookbook_colab.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells")

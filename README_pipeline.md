# Anime Lookbook Pipeline

Biến một **YouTube Short** thành video lookbook phong cách **anime** (giữ nhạc gốc).
Một lệnh duy nhất: tải → tách cảnh → chuyển anime (FLUX.1-Kontext-Dev, **miễn phí**) → ghép video.

## Cài đặt
1. `python -m pip install -r requirements.txt`  (yt-dlp, gradio_client, pytest)
2. Lấy HF token miễn phí tại https://huggingface.co/settings/tokens (loại **Read**).
3. Lưu token: tạo file `.hf_token` ở thư mục gốc dự án, dán token vào (1 dòng).
   (Hoặc đặt biến môi trường `HF_TOKEN`.)

`ffmpeg` và `ffprobe` phải có sẵn trên PATH.

## Chạy
```
python make_anime_lookbook.py "https://www.youtube.com/shorts/XXXXXXXXXXX"
```
Tuỳ chọn:
- `--engine animegan|flux`  — **mặc định `animegan`**: chạy AnimeGAN trên CPU, **free + không giới hạn** (không cần token/GPU/quota), nhưng là filter mềm (mặt mờ). `flux` = FLUX Kontext trên cloud (đẹp hơn, vẽ nhân vật anime) nhưng giới hạn quota ZeroGPU + cần `HF_TOKEN`.
- `--anime-style shinkai|hayao|paprika`  — phong cách AnimeGAN (mặc định shinkai), chỉ khi `--engine animegan`
- `--scene-threshold 0.3`  — ngưỡng tách cảnh (thấp hơn = nhiều cảnh hơn)
- `--prompt "..."`  — mô tả phong cách anime (chỉ khi `--engine flux`)
- `--resolution 1080x1920`  — mặc định: bằng video gốc

Output có engine trong tên: `anime_lookbook_<id>_animegan.mp4` hoặc `..._flux.mp4`.

## Kết quả
Mỗi lần chạy tạo thư mục `runs/<video_id>/`:
- `source.mp4` — video gốc tải về
- `frames/` — ảnh tách theo từng cảnh
- `anime/` — ảnh đã chuyển sang anime
- `scenes.json` — mốc thời gian + thời lượng mỗi cảnh
- `anime_lookbook_<video_id>.mp4` — **video kết quả** (giữ nhạc gốc, khớp nhịp đổi cảnh)

## Chạy trên Colab (GPU free — không giới hạn quota ZeroGPU)
Dùng `anime_lookbook_colab.ipynb` khi muốn làm video nhiều cảnh mà không vướng hạn mức 5 phút/ngày:
1. Mở https://colab.research.google.com → **File → Upload notebook** → chọn `anime_lookbook_colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Một lần: vào https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev bấm **Agree** (model gated).
4. **Runtime → Run all**, nhập HF token + URL Short. Video tự hiện ra và tải về.

FLUX Kontext chạy ngay trên GPU free của Colab (lượng tử hoá 4-bit cho vừa T4) → không tốn quota ZeroGPU. ~1–3 phút/ảnh; ảnh đã tạo được giữ để chạy lại.

## Ghi chú
- Engine anime miễn phí chạy trên HF ZeroGPU (FLUX.1-Kontext-Dev, 20 steps). Token free có hạn mức GPU/ngày.
- Ảnh anime được **lưu ngay khi xong** → nếu hết quota giữa chừng, chạy lại **cùng URL** sẽ tiếp tục từ ảnh còn thiếu (bỏ qua ảnh đã tạo). Quota reset theo ngày.
- Ảnh lỗi (sau vài lần thử lại) sẽ bị bỏ qua và ghi log, không làm hỏng cả mẻ.

# Spec: Pipeline tự động YouTube Short → Anime Lookbook

**Ngày:** 2026-06-02
**Dự án:** Anh affiliate (D:\Anh affiliate)
**Trạng thái:** Đã duyệt thiết kế (hướng A) — chờ duyệt spec

---

## 1. Mục tiêu

Tự động hóa toàn bộ chuỗi xử lý bằng **một lệnh duy nhất**: nhận 1 URL YouTube Short → tải về → tách ảnh theo cảnh → chuyển sang anime → ghép thành video lookbook (giữ nhạc gốc).

Thay thế quy trình thủ công hiện tại (tách frame tay + Canva), vốn vướng giới hạn quota Canva và không tự động tải file về được.

## 2. Quyết định thiết kế (đã chốt với người dùng)

| Khâu | Lựa chọn | Ghi chú |
|------|----------|---------|
| Tách ảnh | Tự động theo cảnh (scene detection) | 1 ảnh đại diện / mỗi lần đổi outfit |
| Engine anime | HF Space `prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast`, LoRA `Photo-to-Anime` | Miễn phí (ZeroGPU), gọi qua `gradio_client` |
| Tự động hóa | Một lệnh duy nhất (one-shot) | Có lưu file trung gian để không mất công khi lỗi |
| Âm thanh | Giữ nhạc gốc của video | Khớp nhịp với điểm đổi outfit |
| Hướng triển khai | A — một script Python điều phối | Modular bên trong, có cờ resume |

## 3. Kiến trúc

Một script điều phối duy nhất: `make_anime_lookbook.py <youtube_url>`.

- Bên trong chia thành các hàm theo từng khâu (`download`, `extract_scenes`, `to_anime`, `assemble`).
- Chạy tuần tự cả 4 khâu (one-shot).
- Lưu mọi sản phẩm trung gian xuống đĩa.
- Cờ tùy chọn: `--from <stage>` (chạy lại từ một khâu), `--scene-threshold`, `--prompt`, `--resolution`.

```
make_anime_lookbook.py <url>
   │
   ├─ 1. download()      → runs/<id>/source.mp4
   ├─ 2. extract_scenes()→ runs/<id>/frames/*.jpg + scenes.json
   ├─ 3. to_anime()      → runs/<id>/anime/*.png
   └─ 4. assemble()      → runs/<id>/anime_lookbook_<id>.mp4
```

## 4. Chi tiết từng khâu

### Khâu 1 — Tải (yt-dlp)
- **Input:** URL YouTube Short.
- **Xử lý:** `yt-dlp -f "bv*+ba/b" --merge-output-format mp4 -o "runs/<id>/source.mp4" <url>`. `<id>` = video id do yt-dlp trả về.
- **Output:** `source.mp4` (kèm audio gốc).
- **Lỗi:** URL sai/private/chặn vùng → báo lỗi rõ ràng và dừng.

### Khâu 2 — Tách theo cảnh (ffmpeg)
- **Input:** `source.mp4`.
- **Xử lý:**
  1. Dò mốc đổi cảnh: `ffmpeg -i source.mp4 -filter:v "select='gt(scene,0.3)',metadata=print:file=scenes_raw.txt" -an -f null -` → parse `pts_time` từ file.
  2. Luôn thêm mốc t=0 (cảnh đầu).
  3. Mỗi mốc xuất 1 ảnh nét cao: `ffmpeg -ss <t> -i source.mp4 -frames:v 1 -q:v 2 frames/scene_NN_t<t>s.jpg`.
  4. Tính thời lượng mỗi cảnh: `dur[i] = t[i+1] - t[i]`; cảnh cuối = `tổng_thời_lượng - t[cuối]`.
  5. Ghi `scenes.json`: danh sách `{index, t_start, duration, frame_path}`.
- **Output:** `frames/scene_NN_t<t>s.jpg`, `scenes.json`.
- **Fallback:** nếu số cảnh < 2 hoặc > 40 → chuyển sang cắt đều mỗi ~2.5s và ghi log cảnh báo.
- **Tham số:** ngưỡng scene mặc định 0.3 (chỉnh qua `--scene-threshold`).

### Khâu 3 — Chuyển anime (gradio_client → HF Space)
- **Input:** các ảnh trong `frames/`.
- **Xử lý:**
  - `from gradio_client import Client`; `client = Client("prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast", hf_token=os.environ["HF_TOKEN"])`.
  - **BƯỚC ĐẦU TIÊN khi code:** chạy `client.view_api()` để lấy đúng tên endpoint + thứ tự/kiểu input thật (Gradio có thể nhận filepath qua `handle_file()` thay vì `image_b64`). Tham số đã biết qua MCP: `image`, `lora_adapter="Photo-to-Anime"`, `prompt`, `steps=4`, `guidance_scale=1`, `seed`, `randomize_seed`.
  - Gọi **tuần tự** từng ảnh (tôn trọng giới hạn ZeroGPU).
  - **Lưu ngay** mỗi ảnh kết quả vào `anime/scene_NN.png` sau khi xong.
  - Prompt mặc định (nhẹ): giữ nguyên outfit, dáng đứng, toàn thân, nền sạch.
  - **Retry** với backoff khi lỗi tạm thời (hàng đợi đầy / GPU timeout). Nếu một ảnh thất bại hẳn → bỏ qua, ghi log, **không dừng cả mẻ**.
- **Output:** `anime/scene_NN.png`.

### Khâu 4 — Ghép video (ffmpeg)
- **Input:** `anime/*.png` + `scenes.json` + `source.mp4` (lấy audio).
- **Xử lý:**
  1. Tạo `list.txt` cho concat demuxer, mỗi ảnh kèm `duration` = thời lượng cảnh tương ứng (giữ nguyên nhịp gốc).
  2. Dựng slideshow: scale ảnh về đúng W×H video gốc (đảm bảo kích thước chẵn), `-pix_fmt yuv420p`.
  3. Chèn audio gốc: `ffmpeg -i slideshow.mp4 -i source.mp4 -map 0:v:0 -map 1:a:0 -c:v libx264 -c:a aac -shortest anime_lookbook_<id>.mp4`.
  - Vì tổng thời lượng slideshow = thời lượng gốc → audio khớp với các điểm đổi outfit.
- **Output:** `runs/<id>/anime_lookbook_<id>.mp4`.

## 5. Cấu trúc thư mục mỗi lần chạy

```
runs/<video_id>/
  source.mp4
  frames/   scene_01_t0.0s.jpg, scene_02_t2.5s.jpg, ...
  anime/    scene_01.png, scene_02.png, ...
  scenes.json
  anime_lookbook_<video_id>.mp4   ← kết quả cuối
```

## 6. Mặc định video (đã duyệt)

- **Độ phân giải:** bằng video gốc (thường 1080×1920). Chỉnh qua `--resolution`.
- **Nhịp:** giữ nguyên nhịp gốc (mỗi ảnh anime hiển thị đúng bằng thời lượng cảnh gốc).
- **Chuyển cảnh:** cắt thẳng (faithful sync với audio). Crossfade/zoom: tắt mặc định.
- **Anime:** LoRA `Photo-to-Anime` + prompt nhẹ giữ outfit/dáng/toàn thân.

## 7. Phụ thuộc & chuẩn bị

- `pip install yt-dlp gradio_client` (Python 3.11 + ffmpeg 8.1 đã có sẵn trên máy).
- **HF token** miễn phí (hf.co/settings/tokens) đặt vào biến môi trường `HF_TOKEN` để tăng quota ZeroGPU, tránh bị chặn.

## 8. Rủi ro & giả định cần xác minh khi triển khai

1. **gradio_client API shape** — phải chạy `client.view_api()` để biết tên endpoint và kiểu input thật (filepath qua `handle_file()` hay base64). *Đây là việc đầu tiên khi code.*
2. **Chất lượng anime free** — test 1 ảnh `input/origin/outfit01/origin.jpg` trước khi chạy cả mẻ; so sánh với style anime hiện có.
3. **Quota/uptime ZeroGPU** — Space có thể sleep/đầy hàng đợi; cần retry + thông báo rõ.
4. **Scene detection** — ngưỡng 0.3 có thể bắt nhầm/sót khi camera rung; có fallback cắt đều.

## 9. Tiêu chí thành công

- Một lệnh `python make_anime_lookbook.py <url>` tạo ra video anime lookbook hoàn chỉnh, giữ audio gốc, khớp nhịp đổi outfit.
- File trung gian (frames, anime, scenes.json) được lưu lại đầy đủ.
- Xử lý ổn định với số cảnh thay đổi (có fallback); một ảnh lỗi không làm hỏng cả mẻ.

## 10. Ngoài phạm vi (YAGNI)

- Không có điểm dừng/giao diện duyệt (người dùng chọn one-shot).
- Không chèn chữ overlay (có thể thêm sau).
- Không xử lý hàng loạt nhiều URL trong 1 lần chạy (mỗi lần 1 URL).
- Không làm GUI.
- Chưa tích hợp upload tự động lên nền tảng (TikTok/YouTube).

---

> Lưu ý: Thư mục này (`D:\Anh affiliate`) hiện **chưa phải git repo**, nên spec chỉ được lưu file, chưa commit. Nếu muốn quản lý phiên bản, có thể `git init` sau.

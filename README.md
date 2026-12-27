# LaneGuard

Phát hiện xe đi sai làn trong video giao thông Việt Nam: YOLO11n 6 lớp + ByteTrack, web demo FastAPI/HTML5, lõi C++ ARM64, mô phỏng Pi 5 bằng QEMU.

Chỉ kết luận **đi sai làn**. Không xét ngược chiều, không nhận biển báo, không tính tốc độ, không tự động xử phạt.

## Quy tắc làn

Chỉ xét **nửa phải đường theo chiều xe đi**. Mặc định 2 làn:

- `lane_1` (sát lề, phải nhất): xe máy, xe đạp.
- `lane_2`: ô tô, xe buýt, xe tải, xe van.

6 lớp phương tiện của model: `bicycle, bus, car, motorbike, truck, van`. Mỗi làn có thể ghi đè bằng `allowed_classes` trong `lanes.json`.

## Tính năng

- Web UI thuần HTML5/CSS/JS: chọn nguồn (video mẫu, upload, camera live YouTube), vẽ hình thang nửa phải đường chia 2 làn cố định (không có tùy chọn số làn), vạch chia làn kéo được để khớp vạch kẻ thực tế (mặc định theo `results/lanes.json`), xem clip vi phạm trực tiếp. Không cuộn toàn trang, không header; input bên trái, output bên phải.
- Backend FastAPI: job chạy nền, đẩy clip/thumbnail live, nút Dừng, live chạy đến khi Dừng hoặc đóng tab.
- Lõi C++17 + ONNX Runtime + OpenCV: detect, ByteTrack, rule làn, xác nhận chuỗi frame liên tiếp, xuất CSV + clip.
- Mô phỏng Pi 5 bằng QEMU ARM64 với VM Ubuntu tối giản.
- **Tự động chuyển sang video đã đăng khi livestream bị offline** — yt-dlp kiểm tra trạng thái, nếu live=false thì dùng recording URL có sẵn.
- Stats inside summary table (compact row replacing separate panel).
- Route-aware CSP: `frame-src https://www.youtube.com` on `/`, `frame-src 'none'` on `/static/*`.

## Yêu cầu

- Python 3.11+ (repo đang dùng 3.14), FFmpeg, OpenCV runtime.
- GPU CUDA tùy chọn (web demo dùng `cuda:0` nếu có, không thì `cpu`).
- C++: CMake, OpenCV dev, ONNX Runtime ARM64/x86_64.
- Docker (tùy chọn) và QEMU (cho phần nhúng).

## Chạy web demo

Docker (khởi động thủ công, không auto-restart, không tự chạy job):

```bash
docker compose build web
docker compose up web
# mở http://127.0.0.1:8000
```

Không dùng Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn webapp.main:app --host 0.0.0.0 --port 8000
```

Trang mở ra chưa chạy gì. Chọn nguồn → căn làn → bấm **"Xác nhận làn & chạy"**.

### Tối ưu tốc độ detection (cho live stream)

- Mô hình **INT8 640px** (`yolo11n_6c_ft_int8_640.onnx`) nhanh ~2-3× so với FP32 trên ARM64 (Pi 5).
- Ngưỡng tin cậy **conf = 0.20** (`WEB_CONF=0.20`) phát hiện thêm xe ở luồng live (gỡ nhiễm,Partial occlusion).
- Cài đặt: `export WEB_WEIGHTS=models/yolo11n_6c_ft_int8_640.onnx` && `export WEB_CONF=0.20`.

Live chạy đến khi bấm **Dừng** hoặc đóng tab.

### Tự động chuyển sang video đã đăng khi offline

Khi nguồn YouTube live kết thúc, LaneGuard sẽ tự động kiểm tra và chuyển sang video đã đăng (recorded) nếu có sẵn. Yêu cầu:

- yt-dlp phải có sẵn trên hệ thống
- Kiểm tra `check_live_status` trả về `available_recording_url`
- Pipeline sẽ chuyển source tự động và tiếp tục detect trên video đã đăng

## Lõi C++

```bash
cd cpp
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release        # thêm -DLANEGUARD_PI5=ON khi build ARM64
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/laneguard_cpp --source ../20221003-115037.mp4 \
  --model ../models/yolo11n_6c_int8_640.onnx \
  --lanes ../results/lanes.json --out runs/cpp
```

`--detect-only` chỉ đo detect; `--threads N` đặt số thread ONNX Runtime (Pi 5 nên dùng 4).

## Model và dữ liệu

Dataset Kaggle `daudshah/vehicle-detection-dataset` (9.440 ảnh, 7 lớp). Lớp `rickshaw` bị bỏ (xoá box, bỏ ảnh chỉ có rickshaw) → 6 lớp: 7517 ảnh train, 1057 valid, 810 test.

### Lý do chọn dataset và split

- Dataset có sẵn nhãn YOLO cho đúng nhóm xe cần phân làn (`bicycle`, `bus`, `car`, `motorbike`, `truck`, `van`); bỏ `rickshaw` vì không thuộc rule và không phổ biến ở VN (xoá 56 ảnh chỉ có rickshaw, còn 9384 ảnh).
- Giữ nguyên split gốc Kaggle thay vì tự chia lại để so sánh công bằng với model gốc và tránh rò rỉ ảnh cùng cảnh/video.
- Fine-tune chỉ nhằm cải thiện metric (mAP, F1, MAPE đến xe...): ft1 train trên `train` (7517 ảnh), ft2 train trên `train+valid` (8574 ảnh); `test` 810 ảnh luôn là holdout sạch. Không gộp test vào train (9384 ảnh) vì khi đó mAP/F1/MAPE là in-sample, không còn cơ sở đánh giá.
- Test nhỏ (`truck` 56 box, `van` 264 box) nên AP hai lớp này dao oscil mạnh, chỉ mang tính tham khảo.

```bash
python scripts/prepare_dataset.py
python scripts/train_yolo11n.py --data data/vehicle-detection-6c/data.yaml \
  --epochs 30 --imgsz 640 --batch 16 --device 0
python scripts/evaluate_yolo.py --weights models/yolo11n_6c.pt \
  --data data/vehicle-detection-6c/data.yaml --split test \
  --output results/eval_yolo11n_6c_pt.json
python scripts/export_onnx.py --weights models/yolo11n_6c.pt \
  --output models/yolo11n_6c_640.onnx --imgsz 640
python scripts/quantize_onnx.py --input models/yolo11n_6c_640.onnx \
  --output models/yolo11n_6c_int8_640.onnx
```

### Kết quả trên tập test (810 ảnh, 2276 box):

| Model | imgsz | mAP50 | mAP50-95 | Ghi chú |
|---|---:|---:|---:|---|
| `yolo11n_6c.pt` | 640 | 0.539 | 0.364 | PyTorch/CUDA |
| ONNX FP32 | 640 | 0.526 | 0.355 | |
| ONNX INT8 | 640 | 0.513 | 0.346 | nhỏ 3.6×, **mặc định (ARM64/FP32 tương thích)** |
| ONNX INT8 | 416 | 0.484 | 0.319 | nhanh 1.8×, mất 0.03 mAP50 |

`truck`/`van` còn yếu (thiếu mẫu trong dataset) — xem mục Hạn chế.

Fine-tune thêm 100 epoch từ model trên (`runs/train_ft.log`) cho bản cải thiện `models/yolo11n_6c_ft.pt` + ONNX/INT8 `models/yolo11n_6c_ft_*`:

| Model | mAP50 | mAP50-95 | F1 @ conf 0,25 | MAPE đến xe ↓ |
|---|---:|---:|---:|---:|
| gốc | 0,539 | 0,364 | 0,716 | 0,342 |
| fine-tune | **0,544** | **0,378** | **0,728** | **0,306** |
| INT8 640 (fine-tune) | 0,534 | 0,357 | — | — |

Web/Docker mặc định dùng bản fine-tune (`WEB_WEIGHTS` đổi được về model gốc `models/yolo11n_6c.pt`). Phương án ft2 (train trên `train+valid`, 50 epoch, mixup 0,1) có MAPE tốt nhất 0,291 (accuracy 70,9%) nhưng mAP50 0,526 và F1 @0,25 0,722 thấp hơn ft1; giữ làm phương án ưu tiên đến xe. Chi tiết các lần chạy trong `results/finetune_comparison.json`.

### T1 — So sánh LR và bổ sung dữ liệu (chỉ chọn trên validation)

Dataset v2 (`data/vehicle-detection-6c-v2`, script `scripts/prepare_dataset.py --extra-manifest`) giữ nguyên ảnh/label valid/test và thêm **900 ảnh traffic-camera MIO-TCD Localization** (CC BY-NC-SA 4.0) chỉ vào train: truck 493→1039 box, van 1871→2285, motorbike 3375→3495. Quy trình chọn/khử gần trùng nằm ở `scripts/import_mio_tcd.py`; manifest + kiểm tra label ở `dataset_manifest.json` / `class_counts.json`.

| Run | Dữ liệu | Optimizer / LR | val mAP50 | val mAP50-95 | F1 @0,25 | MAPE đếm |
|---|---|---|---:|---:|---:|---:|
| base (`yolo11n_6c.pt`) | gốc | — | 0,6126 | 0,3997 | 0,7415 | 0,0908 |
| A | gốc | AdamW 0,001 | 0,6340 | 0,4146 | 0,7526 | 0,1119 |
| B | v2 | AdamW 0,001 | 0,6391 | 0,4158 | 0,7488 | 0,0591 |
| C | v2 | AdamW 0,0003 | 0,6394 | 0,4140 | 0,7479 | 0,0707 |
| ft1 (đang dùng) | gốc | MuSGD 0,01 (auto), 100 epoch | **0,6513** | **0,4269** | **0,7597** | **0,0487** |

Không run T1 nào vượt ft1 trên validation nên **không promote**; giữ `ft1` + INT8 640. Chi tiết val/AP từng lớp/op25: `results/t1_comparison.json`; log và checkpoint: `runs/t1_exp/`.

### Fix3 — fine-tune INT8, ROI theo lane frame và livestream

Xem [bảng kết quả](results/fix3/comparison.md) và [nhật ký thí nghiệm](results/fix3/README.md): recipe, class metrics, SHA-256, log và checkpoint từng phiên bản. Trên validation đã loại trùng, fine-tune D 5 epoch + dynamic INT8 đạt mAP50-95 0,4130 / F1 0,7553 / MAPE 0,0408, so với ft1 INT8 0,4080 / 0,7510 / 0,0601. Kết quả hứa hẹn nhưng chưa có seed lặp/test độc lập nên **chưa promote**. ROI 384×320 đo median 24,17 FPS so với 8,64 FPS full-frame, nhưng dùng điểm dương thủ công nhỏ; ROI vẫn opt-in. Livestream thử 123 giây: 29,49 FPS xử lý trên 30,53 FPS giải mã, queue p95 135 ms; pipeline đánh dấu frame bằng chứng thiếu, chưa xác nhận độ chính xác vi phạm. Xem README Fix3 để biết giới hạn và phép đo.

## Mô phỏng Raspberry Pi 5

Pi 5 = 4× Cortex-A76, 4 GB. QEMU chưa mô phỏng SoC BCM2712 nên dùng `-machine virt -cpu cortex-a76`, 4 vCPU/4 GB (profile `pi5`, đúng spec) hoặc 8 vCPU/8 GB (`PERF=1`) để giả lập nhanh hơn.

VM được tối giản: boot trực tiếp kernel, raw disk, không UEFI, không cloud-init, không snapd, journald ghi RAM, 7 service. Boot tới SSH ~22–25 s. Dung lượng đĩa dùng ~835 MB.

Dựng VM lần đầu (tải cloud image, tạo SSH key, trim guest, xuất raw disk):

```bash
./scripts/setup_pi5_vm.sh
```

Boot:

```bash
./scripts/pi5_qemu.sh            # 4 vCPU / 4 GB, đúng spec Pi 5
PERF=1 ./scripts/pi5_qemu.sh     # 8 vCPU / 8 GB, giả lập nhanh nhất
```

SSH: `ssh -p 2222 -i /tmp/opencode/vm/id_ed25519 ubuntu@127.0.0.1`.

Quy trình dựng VM và build ARM64 nằm trong `CAU_TRUC_VA_HOAT_DONG.md`.

### Tốc độ

Mốc Pi 5 thật lấy từ khóa luận tham chiếu (YOLO11n, ONNX, Pi 5):

- FP32 640 = 3,79 FPS; INT8 640 = 8,68 FPS; INT8 416 = 14,60 FPS.

QEMU/TCG chậm hơn Pi 5 thật nhiều lần. Đo trong VM 8 vCPU/8 GB, 8 thread (10 frame, detect-only, video mẫu 640×360):

| Model | QEMU FPS | Ước tính Pi 5 | Mốc Pi 5 thật |
|---|---:|---:|---:|
| FP32 · 640 | 0,27 | 3,7 | 3,79 |
| INT8 · 640 | 0,65 | 8,8 | 8,68 |
| INT8 · 416 | 1,13 | 15,4 | 14,60 |

Profile 4 vCPU/4 thread (đúng spec Pi 5) chậm hơn ~1,28 lần: INT8 640 0,50 FPS. Hệ số hiệu chuẩn ~13,6× (8 vCPU) hoặc ~17,6× (4 vCPU), sai lệch ước tính −1,3% … +5,8% ở 8 vCPU. Đây là **ước tính**, không phải số đo Pi 5 của đồ án; QEMU chỉ chứng minh phần mềm chạy đúng trên ARM64.

Web demo trên PC (736 frame, cùng model):

| Thiết bị | FPS end-to-end |
|---|---:|
| RTX 3060 (`cuda:0`) | 54,19 |
| CPU (20 threads) | 21,55 |

### Tự nhiên xử lý khi livestream offline

Khi nguồn YouTube live kết thúc, LaneGuard tự động:

1. Kiểm tra trạng thái live qua `check_live_status()` với cache 45s
2. Nếu `live=false` và `available_recording_url` có sẵn → chuyển source sang URL video đã đăng
3. Hiển thị progress: "Livestream offline, chuyển sang video đã đăng"
4. Tiếp tục detect và tracking trên video đã đăng với cùng model/cấu hình

## Hạn chế

- Không có Pi 5 thật: FPS Pi 5 chỉ là ước tính hiệu chuẩn; QEMU không mô phỏng GPIO, camera CSI, GPU VideoCore.
- QEMU TCG chậm hơn phần cứng thật, FPS tuyệt đối phụ thuộc tải máy host.
- Runtime ARM64 build trên Ubuntu 24.04 cần glibc ≥ 2.38; Raspberry Pi OS Bookworm (glibc 2.36) phải build lại trong sysroot Bookworm.
- Model 6 lớp còn yếu với `truck`/`van` do dataset mất cân bằng.
- Rule làn mặc định là giả định 2 làn; đường thật cần chỉnh làn và `allowed_classes` theo biển báo/vạch kẻ.
- Kết quả chỉ để thống kê/nghiên cứu, không phải bằng chứng xử phạt (xem `PHAP_LY.md`).

## Cấu trúc

```
webapp/     FastAPI backend + UI HTML/CSS/JS
cpp/        lõi C++17 (ONNX Runtime, OpenCV, ByteTrack)
models/     yolo11n_6c.pt và ONNX FP32/INT8
results/    lanes mẫu, benchmark, đánh giá model
scripts/    chuẩn bị dữ liệu, train, eval, export, quantize, QEMU
scripts/vm/ trim VM Ubuntu ARM64 cho QEMU
tests/      pytest cho rule, clip, web API
docs/       sơ đồ khối (workflow.html, block_diagram_2_3.html, so_do_khoi.svg)
```

`khoa_luan.ipynb` là notebook gốc tham chiếu của khóa luận (COCO, kể cả ngược chiều), giữ nguyên để đối chiếu; pipeline v2 chỉ dùng 6 lớp và rule sai làn như mô tả ở trên.

Tài liệu chi tiết: `CAU_TRUC_VA_HOAT_DONG.md`, `huong_dan.txt`, `PHAP_LY.md`.

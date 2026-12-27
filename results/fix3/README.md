# LaneGuard — nhật ký thí nghiệm fine-tune INT8, ROI theo làn và livestream

Bảng tổng hợp: [trước/sau](comparison.md). Số liệu từng lớp và thông tin file: `val/*.json`, `val/*.csv`. Lịch sử từng epoch, bản sao cấu hình, log train/eval và checksum D/E: [`training/`](training/).
Phân tích đầy đủ: [`uncertainty.json`](uncertainty.json). Paired bootstrap 20.000 lần, lấy mẫu theo ảnh, cùng chỉ số ảnh giữa chín model. CI phản ánh biến thiên trong validation split, không phản ánh domain khác hay seed train. D-INT8 so ft1-INT8: chênh lệch F1 +0,0052, 95% CI [−0,0016, +0,0120]; MAPE −0,0149, CI [−0,0627, +0,0513]. Cả hai CI còn chứa 0: chưa có bằng chứng chắc chắn D tốt hơn. ROI Clopper–Pearson trên 27 điểm chọn có chủ đích; FPS có 3 lượt nên báo range; live camera chỉ có một cửa sổ đo.

## Thiết kế và phiên bản

Ba phép đo trả lời ba câu hỏi khác nhau:

1. **Fine-tune/INT8:** độ chính xác nhận diện sáu lớp trên cùng validation đã lọc ảnh trùng, đầu vào 640×640.
2. **ROI theo lane frame:** tốc độ và độ bao phủ đối tượng trong hai làn trên đúng 736 frame của video mẫu, cùng checkpoint `ft1`, cùng INT8, cùng ngưỡng.
3. **Livestream:** số frame thực sự được đọc và xử lý mỗi giây theo đồng hồ; dùng video ghi lại để tách ảnh hưởng mạng khỏi thời gian suy luận.

`baseline_sha256.json` lưu dấu vân tay 65 tệp ban đầu. Kết quả lịch sử giữ ở [`../finetune_comparison.json`](../finetune_comparison.json) và [`../t1_comparison.json`](../t1_comparison.json); mỗi run còn `args.yaml`, `results.csv`, log, `best.pt` và `last.pt` trong `runs/`. Các điểm AP từ các tập hoặc giao thức khác nhau không được trừ trực tiếp.

| Phiên bản | Mục đích và cấu hình thực tế |
|---|---|
| base | COCO → 6 lớp, 30 epoch. `optimizer=auto` đã chọn AdamW, LR 0,001 (không phải LR 0,01 được yêu cầu). |
| ft1 | base → train gốc, 100 epoch, cosine. `optimizer=auto` chọn MuSGD LR 0,01 (không phải LR 0,005 được yêu cầu). |
| ft2 | ft1 → train+valid, 50 epoch, mixup 0,1, `auto` chọn AdamW LR 0,001. Chỉ ghi lại kết quả lịch sử; ft2 đã thấy validation nên không dùng để so sánh lựa chọn. |
| A/B/C | 40 epoch, seed 42, batch 16, 640, AdamW. A: train gốc, 0,001; B: thêm 900 ảnh MIO-TCD vào train, cùng LR; C: giống B, LR 0,0003. |
| D | Từ ft1, train đã lọc của v2, 5 epoch; AdamW LR 0,00005, cosine, LR cuối 0,1×, warmup 0,5 epoch, seed 42, batch 16, 640, không mosaic/mixup. Xuất FP32, sau đó dynamic INT8. |
| E | Cùng checkpoint, split và công thức D, thêm mô phỏng W8A8 ở 87 Conv2d đang học, gradient STE. Chọn `best.pt` qua EMA float trên validation, sau đó đo ONNX thực tế. Đây là fine-tune có mô phỏng lượng tử hóa; đồ thị triển khai vẫn do ONNX Runtime lượng tử hóa động. |
| ft1 static | Giữ weights ft1, hiệu chuẩn QDQ theo kênh trên 320 ảnh **train**, seed 42. Bản opset 12 lỗi `DequantizeLinear: axis`; giữ lỗi làm đối chứng kỹ thuật. Bản opset 17 nạp được. |
| ft1 mixed | Dynamic INT8, giữ nhóm Conv đầu, sáu đầu ra tọa độ/phân loại và DFL ở FP32; đánh giá tác động phần biên lên độ chính xác. |

### Dữ liệu và giao thức

- `audit.json`: loại 4 ảnh validation trùng byte với train và 16 mục train (4 giao train/val, 12 bản lặp). Train còn **8401 ảnh / 24693 hộp**; validation **1053 ảnh / 3027 hộp**. Không chọn model bằng test 810 ảnh. Kiểm tra SHA-256 chỉ phát hiện trùng chính xác; chưa xác nhận các ảnh gần trùng hoặc cùng phiên quay ở toàn bộ dữ liệu gốc.
- Nguồn bổ sung MIO-TCD Localization có giấy phép **CC BY-NC-SA 4.0**. `calibration.txt` chỉ chứa tên ảnh train. Dùng `scripts/prepare_t2.py` để tái tạo từ v2, không ghi đè dataset cũ.
- Cùng ONNX Runtime CPU, batch 1, 640², AP tại ngưỡng đưa vào NMS 0,001, NMS IoU 0,7. F1 vận hành là vi mô tại conf 0,25, ghép tối đa một hộp thật mỗi dự đoán theo IoU ≥0,5. MAPE lấy trung bình sai số đếm theo lớp trên cả split. Đây không phải sai số đếm track của video.
- Báo cáo hiệu năng dùng PC x86_64, CPU affinity 4 lõi cho ROI, RTX 3060 cho phép đo live. Không suy ra FPS Raspberry Pi từ phép đo PC. Runtime 1.23.2 x86_64 không nạp được `ConvInteger` của bản động trong môi trường này; chạy được với 1.32.0.
- D lần đầu không tạo checkpoint do Python 3.14 không chia sẻ được RAM cache cho DataLoader trong môi trường này. Giữ `runs/t2_exp/D_start_failure_shm/`; lần D/E chính thức cùng 4 worker, không cache RAM.

### ROI: cách đọc kết quả

`results/lanes.json` chứa hai polygon hiệu chỉnh trên video mẫu. ROI hợp cả hai làn cộng đệm 5%, tọa độ nửa mở `(282,29)–(585,360)` = 303×331 pixel. Đệm 10% cũng được đo. Tracker thấy một ảnh mỗi frame; tâm đáy bbox được đưa về ảnh gốc đúng một lần trước khi gán làn. Bằng chứng xuất từ khung gốc 640×360.

- So **full640 → crop640** để tách ảnh hưởng crop khỏi độ phân giải. Sau đó **crop640 → crop416/rectangular** để đo giảm kích thước tensor; crop không tự giảm số phép toán của ONNX có shape 640×640.
- `roi_probe_points.csv`: mẫu thăm dò dương thủ công, đánh dấu thân xe trên một camera, frame 1-based, tọa độ gốc. Một hit cần track đúng lớp, điểm nằm trong bbox với dung sai 3 px, tâm đáy của bbox được gán một trong hai làn. ID đổi đếm giữa các điểm được ghép của cùng xe. Đây không phải bộ nhãn hộp đầy đủ, chưa đủ tính AP/precision/F1 sự kiện hay IDF1. Số clip do hệ thống sinh không đồng nghĩa số vi phạm đúng.
- Cùng video, track ByteTrack, conf 0,25, NMS 0,5, cùng xuất bằng chứng và 20 frame khởi động. `track_fps` đo steady-state đọc + suy luận + tracking; `e2e_fps` tính cả khởi động, luật và xuất clip. Mỗi phiên bản có CSV track và clip riêng trong `runs/t2_exp/paired*`.

### Livestream: cách đọc kết quả

- Clip Nguyễn Huệ 65,005 s: H.264 854×480, 1950 frame giải mã, 1300 ảnh khác nhau theo SHA-256 pixel. Giá trị hạ tầng 30 FPS đếm frame giải mã; **không** coi frame trùng là ảnh camera độc nhất. Giữ clip nguồn tại `runs/fix3_live_01/live.mkv`; kho kết quả chỉ chứa metadata và checksum.
- Phép đo baseline dùng các cửa sổ 20 s xen kẽ writer tắt/bật. Ở loader mặc định, writer bật cho 0,814–1,118 FPS; tắt cũng chỉ 1,402–1,455 FPS. Model forward chỉ khoảng 4,7–5,9 ms. Loader có buffer + writer cho 29,028–29,277 FPS; cửa sổ đầu buffer tắt writer có backlog nên vượt 30 FPS ngắn hạn. Giải mã local từng cụm, ghi nhận khoảng trống tới 5,02 s. Video đã ghi khi chạy không chờ thời gian thực đạt median 190,89 FPS sau warmup (decode+detection+track, chưa xuất clip). Dữ liệu gốc: `old_loader.jsonl`, `old_offline.jsonl`, `capture.json`.
- Nhánh mới dùng FIFO 4 frame, báo số frame bỏ và p95 trễ từ lúc decode, không suy ra trễ camera–màn hình. Xác nhận tối thiểu 3 quan sát, thời gian 0,4 s theo PTS ở cấu hình `min_frames=10`, và hướng đi lên. Ngắt chuỗi khi khoảng cách >0,5 s, khi lùi PTS hoặc đổi phiên kết nối; nếu nguồn không có PTS hữu dụng thì ghi rõ dùng thời điểm nhận. Ghi clip bất đồng bộ, giới hạn ảnh bằng chứng và số clip chờ. Lane file `lanes_nguyen_hue_demo.json` chỉ là calibration gần đúng cho benchmark tải, không dùng để kết luận đúng/sai làn ở Nguyễn Huệ.
- Cửa sổ camera thật đạt 29,49 FPS xử lý / 30,53 FPS giải mã, 96,60% coverage, p95 nội bộ 135 ms. Khi dừng cửa sổ còn 4 frame trong FIFO, tách khỏi 124 frame đã bị bỏ. Xuất 21 clip, nhưng bộ đệm bằng chứng bỏ 1.818 lượt lưu frame, gồm cả ứng viên chưa thành sự kiện. Clip bị thiếu có cờ `incomplete`; không dùng 21 clip làm số sự kiện đã được xác minh hoặc bằng chứng đầy đủ. Hai cửa sổ cũ/mới lấy trên cùng camera vào các thời điểm khác nhau; bảng replay cùng nội dung tách riêng.
- Kiểm thử một lượt camera khoảng 123 s và các lượt replay; chưa kiểm tra tải 30 phút/2 giờ, độ chính xác sự kiện toàn đoạn có nhãn, hoặc chạy benchmark mới trên Raspberry Pi 5.
- Probe app sources ngày 2026-12-27: Nguyễn Huệ 854×480 H.264, Quang Trung 854×480 H.264 và Camera mẫu 3 640×360 H.264 đều live. `LiveCapture` + PyAV lấy lần lượt 598, 600 và 240 frame, không reconnect/drop trong cửa sổ ngắn. Đây là số frame nhận trong lúc mở/kéo backlog, không phải FPS camera ổn định. Nguồn mẫu 4 đang offline nhưng có recording; kiểm tra không nhầm recording thành live. Metadata không lưu URL HLS có chữ ký: [`live_source_checks/`](live_source_checks/).
- OpenCV/FFmpeg trong image từ chối TLS certificate HLS dù yt-dlp resolve và FFmpeg CLI probe được. PyAV dùng system TLS CA thành công; `LiveCapture` ưu tiên PyAV cho network URLs, giữ OpenCV cho file/local capture và fallback khi PyAV mở thất bại.

## Diễn giải và quyết định

- **D là ứng viên đáng đo tiếp, chưa thay model mặc định.** Trên validation đã lọc, dynamic INT8 D đạt mAP50-95 0,4130 / F1 0,7553 / MAPE 0,0408; ft1 dynamic INT8 đạt 0,4080 / 0,7510 / 0,0601 theo cùng 1053 ảnh và script này. D chỉ train 5 epoch, AP50 0,6375 thấp hơn ft1 0,6378 một lượng nhỏ. Chênh lệch chưa có seed lặp hoặc test độc lập, nên MAPE/F1 tốt hơn chưa chứng minh generalization tốt hơn.
- **E chứng minh STE/QAT chạy end-to-end, không thắng D hoặc ft1.** E-int8 đạt 0,4100 mAP50-95 / 0,7576 F1 / 0,0521 MAPE. QAT làm tăng thời gian train lên 486 s so với D 201 s trong cấu hình này. Giữ cả hai checkpoint và export để báo cáo; không promote.
- **ROI hẹp + tensor 384×320 nhanh nhất median:** 24,17 end-to-end FPS so với full-frame 640 8,64 (2,80×); frame p95 50,81 ms so với 136,38 ms; tensor bớt 70% số pixel. Điểm dương bắt được 19/27 như full-frame, nhưng tập điểm nhỏ và thiếu nhãn âm. `crop640` một mình chỉ 9,37 FPS; bằng chứng cho thấy lợi ích tốc độ chủ yếu từ tensor nhỏ hơn, không phải chỉ từ mask/crop.
- **Không bật ROI mặc định cho đến khi calibration đúng nguồn và có clip đã gán nhãn.** `lanes_nguyen_hue_demo.json` là calibration benchmark gần đúng để chạy tải. Không dùng sự kiện 7 so với 4 (offline crop/full) hoặc 8 sự kiện replay làm so sánh đúng/sai. ROI mode qua env là opt-in; fallback mặc định vẫn full-frame.
- **Live bắt kịp gần 30 FPS nguồn nhưng bằng chứng còn mất frame.** Camera: 96,60% frame xử lý, 124 frame bỏ ở inference, queue p95 135 ms, 21 clip, 1818 lượt ảnh bằng chứng bị bỏ do cap bộ nhớ. Cờ `incomplete` cần giữ khi trình bày; không tuyên bố đầy đủ clip hay precision luật.
- **Không có con số “50 FPS live”.** 216 FPS ở local MP4 là throughput của loop YOLO GPU, không gồm đồng hồ nguồn, quy tắc và ghi clip. Replay paced và camera là metric end-to-end theo thời gian. Chúng trả lời các câu hỏi khác nhau.

Mỗi JSON validation ghi hash, kích thước, provider và tensor; `roi_measurements.json` chứa toàn bộ từng lượt, không chỉ median. `training/runs.json`, `training/D/args.yaml`, `training/E/args.yaml`, `results.csv`, model và checksum giữ lại recipe và checkpoint. Baseline trước Fix3 vẫn còn nguyên SHA-256 như `baseline_sha256.json`.

### Tái lập

```bash
.venv/bin/python scripts/prepare_t2.py
bash scripts/run_t2.sh
for hw in '384 320' '384 352' '416 352'; do
  read -r h w <<< "$hw"
  p="runs/t2_exp/roi/ft1_${h}x${w}.onnx"
  .venv/bin/python scripts/export_onnx.py --weights models/yolo11n_6c_ft.pt --imgsz "$h" "$w" --output "$p"
  .venv/bin/python scripts/quantize_onnx.py --input "$p" --output "runs/t2_exp/roi/ft1_int8_${h}x${w}.onnx"
done
taskset -c 0,2,4,6 .venv/bin/python -m scripts.benchmark_roi --out runs/t2_exp/reproduce
.venv/bin/python -m scripts.score_roi runs/t2_exp/reproduce
.venv/bin/python -m scripts.benchmark_live --replay runs/fix3_live_01/live.mkv \
  --lanes results/fix3/lanes_nguyen_hue_demo.json --out runs/t2_exp/replay_again
```

Đánh giá lại một checkpoint INT8, cùng phương pháp trong bảng:

```bash
.venv/bin/python scripts/evaluate_yolo.py \
  --data data/vehicle-detection-6c-t2/data.yaml --split val --device cpu \
  --weights runs/t2_exp/E/int8_640.onnx --imgsz 640 --square --batch 1 --workers 2 \
  --conf 0.001 --iou 0.7 --op-metrics --count-mape --count-conf 0.25 \
  --output runs/t2_exp/reproduced_E_val.json
```

Để thử ROI qua web, đặt `WEB_ROI_PADDING=0.05`, `WEB_DEVICE=cpu`, `WEB_WEIGHTS=runs/t2_exp/roi/ft1_int8_384x320.onnx`, `WEB_IMGSZ=384` và `WEB_INPUT_WIDTH=320`. Qua C++: `--roi-padding 0.05 --imgsz 384x320 --model runs/t2_exp/roi/ft1_int8_384x320.onnx`. Dùng đúng file hiệu chỉnh cho nguồn, và giữ `WEB_CONF=0.25` khi tái lập các bảng. Mặc định web dùng box threshold 0,20.

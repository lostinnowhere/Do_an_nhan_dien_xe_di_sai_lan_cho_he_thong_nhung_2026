# YOLO11n: tăng độ phân giải và kết hợp dự đoán

[27 cấu hình theo tập đánh giá](comparison.csv) · [Sáu vòng học của J](J_epochs.csv) · [Nguồn trọng số F, H, I](../t3/README.md)

Giữ sáu lớp, 1.053 ảnh xác thực đã lọc và 810 ảnh kiểm thử. Chấm PyTorch, ảnh vuông, ngưỡng bắt đầu tính mAP 0,001. NMS IoU 0,60 trừ khi ghi khác. Hai cột số trong mỗi tập dưới đây lần lượt là mAP50 và mAP50–95.

| Cấu hình | Xác thực | Kiểm thử | Lượt chạy mạng mỗi ảnh |
|---|---:|---:|---:|
| I, 640 (đợt trước) | 0,6277 / 0,4127 | 0,5691 / 0,3828 | 1 |
| I, 768 | 0,6276 / 0,4099 | 0,5665 / 0,3784 | 1 |
| J, 768 | 0,6328 / 0,4110 | 0,5595 / 0,3785 | 1 |
| I + J, 768 | 0,6375 / 0,4156 | **0,5719 / 0,3847** | 2 |
| H, 800, TTA, NMS 0,50 | **0,6719** / 0,4382 | 0,5200 / 0,3587 | 3 |
| H, 800, TTA, NMS 0,60 | 0,6706 / **0,4410** | 0,5187 / 0,3615 | 3 |
| H + I, 800, TTA | 0,6675 / 0,4402 | 0,5532 / 0,3762 | 6 |

**J** học tiếp từ I trên toàn bộ 8.401 ảnh T2, tăng đầu vào từ 640 lên 768, mở lại 10 mô-đun đầu, batch 24, 4 workers, seed 42, AdamW, lr0 và warmup_bias_lr 0,000075, warmup 0,5 vòng, lịch côsin, lrf 0,1, weight decay hiệu dụng 0,0005625. Tắt Mosaic và MixUp. Đỉnh mAP50–95 trong lúc học ở vòng 4/6. Các phép đo trên dùng `best.pt` chấm riêng.

**Phối hợp:** HI và IJ lấy trung bình tọa độ và điểm lớp tại cùng vị trí lưới của hai mạng trước NMS. TTA của Ultralytics dùng ba tỷ lệ. Thử nghiệm `six` dùng 768, 640 và 512, mỗi cỡ thêm bản lật ngang; đưa dự đoán về hệ tọa độ chung trước NMS. Cột `forwards` đếm số lượt chạy mạng, chưa đo độ trễ camera.

**Giới hạn:** I + J tăng 0,0028 và 0,0019 trên tập kiểm thử so với I ở 640. Ở ngưỡng đếm 0,25, MAPE kiểm thử tăng từ 26,66% lên 29,02%; MAPE xác thực tăng từ 8,06% lên 8,87%. Các lượt tối đa hóa mAP xác thực không dẫn đầu trên kiểm thử. Tập kiểm thử đã được xem nhiều lần, chưa có xác nhận trên nguồn độc lập. Giữ nguyên trọng số triển khai.

## Tái lập

```bash
.venv/bin/python scripts/train_yolo11n.py --model runs/t3/I/weights/best.pt \
  --data data/vehicle-detection-6c-t2/data.yaml --project runs/t4 --name J \
  --epochs 6 --imgsz 768 --batch 24 --workers 4 --optimizer AdamW \
  --lr0 0.000075 --cos-lr --lrf 0.1 --warmup-epochs 0.5 \
  --warmup-bias-lr 0.000075 --mosaic 0 --close-mosaic 0 --mixup 0
.venv/bin/python scripts/evaluate_yolo.py --weights runs/t3/I/weights/best.pt \
  --average-with runs/t4/J/weights/best.pt --split test --imgsz 768 --batch 8 \
  --square --count-mape --op-metrics --output runs/t4/recheck.json
```

Để chấm xác thực, đổi sang `--split val --data data/vehicle-detection-6c-t2/data.yaml`. Dùng `--tta` hoặc `--six-views` cho hai cách suy luận nhiều tỷ lệ. Trọng số học thêm nằm cục bộ trong `runs/`.

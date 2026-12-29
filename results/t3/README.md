# YOLO11n: thử tăng tỷ lệ ảnh có xe tải và xe van

## Mốc so sánh

Trang 79 của báo cáo tham khảo ghi 97,356% khi đếm xe theo dõi trên video Bến Tre, tương ứng MAPE 2,644%. Trang 76 ghi mAP50 0,962 cho bốn lớp. Không có mốc mAP50–95 tương ứng. Muốn kiểm chứng vượt mốc trang 79 cần cùng video, số xe chuẩn theo lớp và quy tắc đếm mỗi xe qua các khung hình.

Ở đây, mỗi ảnh đóng góp tất cả khung bao của nó. Với mỗi lớp, lấy trị tuyệt đối của hiệu giữa tổng số dự đoán và tổng nhãn, chia cho tổng nhãn. **MAPE** là trung bình sáu tỷ lệ đó. Dự đoán thừa ở ảnh này có thể bù cho bỏ sót ở ảnh khác. Vì thế bảng kèm F1 ghép từng khung bao, cùng mAP50 và mAP50–95 đo trên đường cong precision–recall.

## Vì sao thử hai tập học?

Trong [kết quả cũ](../eval_yolo11n_6c_ft_pt.json), mô hình `ft1` dự đoán 0 xe tải so với 56 nhãn và 113 xe van so với 264 nhãn. Riêng hai lớp góp khoảng 26,2 điểm phần trăm vào MAPE 30,59%. Đếm theo tên tệp `adi*` trong bộ gốc cho thấy:

| Tập | Nhãn xe tải trong nhóm | Nhãn xe van trong nhóm |
|---|---:|---:|
| Học | 0 | 11 |
| Xác thực | 0 | 14 |
| Kiểm thử | 56/56 | 197/264 |

Tiền tố tệp chỉ gợi ý khác biệt nguồn ảnh. Cần kiểm tra cảnh quay và cách gán nhãn trước khi quy nguyên nhân. Kết quả kiểm thử cũ đã được dùng để đặt giả thuyết, nên đây là thí nghiệm thăm dò. Cần thêm video độc lập để xác nhận khả năng tổng quát hóa.

## Cấu hình

- `ft1`: mô hình đang dùng, học thêm 100 vòng từ `base`, MuSGD với lr0 thực tế 0,01. [Nhật ký cũ](../fix3/README.md) ghi rõ tốc độ học yêu cầu và thực tế, các lần A–D và giới hạn của `ft2` (đã học cả tập xác thực).
- `D`: học tiếp từ `ft1` trên toàn bộ 8.401 ảnh [T2 đã lọc](../fix3/audit.json). AdamW, lr0 và warmup_bias_lr 0,00005, không đóng băng backbone.
- `F`, `G`, `H`, `I`: cùng khởi tạo từ `ft1`. Lấy tất cả ảnh có xe tải hoặc xe van và chọn ngẫu nhiên cùng số ảnh còn lại, không lặp, giữ mọi nhãn. F/H lấy 2.606 ảnh từ 7.501 ảnh gốc sau lọc; G/I lấy 4.228 ảnh từ 8.401 ảnh có bổ sung MIO-TCD. AdamW, lr0 và warmup_bias_lr 0,00015, đóng băng 10 mô-đun đầu. So sánh F với G phản ánh cả nguồn ảnh và số ảnh học. So với D, nhiều tham số cùng thay đổi.
- D/F/G: 5 vòng, 640 × 640, batch 16, seed 42, lịch côsin, lrf 0,1, warmup 0,5 vòng, Mosaic và MixUp bằng 0. Chấm `best.pt` do Ultralytics chọn khi học. Chỉ dùng ảnh train để cập nhật trọng số.
- H kế thừa cấu hình F, tăng lên 10 vòng, 8 tiến trình nạp ảnh và cache RAM. I kế thừa cấu hình G, giữ 5 vòng, 4 tiến trình nạp ảnh và tắt cache ảnh. H/I dùng batch 48, bật AMP như F/G và tắt `deterministic`, nên có thể chênh lệch giữa các lần chạy. Ultralytics điều chỉnh weight decay thực tế từ 0,0005 xuống 0,000375 khi tăng batch.
- Đánh giá lại bằng Ultralytics 8.4.254, PyTorch trên RTX 3060, ảnh vuông, NMS IoU 0,60, ngưỡng bắt đầu tính mAP 0,001. F1 toàn tập ghép cùng lớp ở IoU ≥ 0,50. F1 và MAPE dùng cùng dự đoán ở ngưỡng 0,25. Không ghép số liệu với các lần đo cũ dùng cách đếm khác.
- TTA là tùy chọn **khi suy luận**: chạy ba tỷ lệ 1, 0,83 và 0,67, lật ngang ở tỷ lệ thứ hai. Tăng chi phí tính toán. Kích thước 800 cũng chỉ dùng khi suy luận. Chưa đo tốc độ trực tiếp với các cấu hình này.

## Kết quả

[CSV theo cấu hình](comparison.csv) ghi trọng số khởi tạo, số ảnh, thông số học, vòng được chọn, thông số chấm, kết quả và mã SHA-256. Mỗi dòng liên kết với tệp JSON qua cột `source`. F1 trong bảng là `op_metrics.f1`. Xem diễn biến từng vòng của [F](F_epochs.csv), [G](G_epochs.csv), [H](H_epochs.csv) và [I](I_epochs.csv). Các chỉ số khi học có thể khác lần chấm riêng do cách tạo lô, kích thước đệm và NMS.

| Mô hình, đầu vào 640 | mAP50 xác thực | mAP50–95 xác thực | MAPE xác thực | mAP50 kiểm thử | mAP50–95 kiểm thử | MAPE kiểm thử | F1 kiểm thử |
|---|---:|---:|---:|---:|---:|---:|---:|
| ft1 | 0,6423 | 0,4166 | 4,83% | 0,5333 | 0,3700 | 30,80% | 0,7282 |
| D | 0,6449 | 0,4184 | 4,62% | 0,5621 | 0,3784 | 29,17% | 0,7266 |
| F | 0,6530 | 0,4238 | 5,66% | 0,5309 | 0,3662 | 30,32% | 0,7263 |
| G | 0,6367 | 0,4148 | 8,46% | 0,5638 | 0,3791 | 26,96% | 0,7243 |
| H | 0,6547 | 0,4234 | 6,39% | 0,5293 | 0,3680 | 30,80% | 0,7305 |
| I | 0,6277 | 0,4127 | 8,06% | **0,5691** | **0,3828** | **26,66%** | 0,7283 |

**I tốt nhất trên ba chỉ số kiểm thử trong đợt này**, nhưng cả ba chỉ số xác thực đều kém ft1. Ở tập kiểm thử, I dự đoán 16 xe tải và 114 xe van, trong đó ghép đúng 6/56 nhãn xe tải và 36/264 nhãn xe van. Chưa đạt mục tiêu đếm xe. Không chọn trọng số triển khai dựa vào kết quả kiểm thử.

**Tốc độ:** G và I dùng cùng 4.228 ảnh trong 5 vòng. Theo cột `time` của Ultralytics, tổng thời gian giảm từ 95,60 xuống 91,89 giây (3,9%). Trung bình vòng 2–5 giảm từ 16,52 xuống 15,17 giây (8,2%). H dùng cache RAM và 8 tiến trình nhưng trung bình sau vòng đầu là 12,30 giây so với 11,64 giây của F. H có thời gian chạy đồng thời với tác vụ chấm khác. Mỗi cấu hình mới chạy một lần; các số đo chưa tách riêng tác động của batch, bộ đệm và tải máy.

**Đọc kết quả:** D cải thiện cả hai mAP và MAPE trên cả hai tập so với ft1, nhưng F1 kiểm thử giảm 0,0016. G cho số đếm gần nhãn kiểm thử hơn, song chỉ 3 trong 12 dự đoán xe tải ghép đúng với 56 nhãn. Với xe van, 37 trong 123 dự đoán ghép đúng với 264 nhãn. Cần bổ sung và rà soát nhãn hai lớp này ở các góc quay tương tự, tách video theo nguồn trước khi chia tập. Giữ nguyên mô hình ứng dụng.

**Thử TTA:** F ở 800 đạt mAP50 0,6709 và mAP50–95 0,4393 trên 1.053 ảnh xác thực. Tăng ngưỡng đếm từ 0,25 lên 0,35 làm MAPE giảm từ 19,07% xuống 12,56%; mAP giữ nguyên vì vẫn tính từ 0,001. Trên 810 ảnh kiểm thử, F ở 800 với TTA và ngưỡng đếm 0,35 đạt 0,5202 / 0,3621 / 30,30%; D cùng cách đo đạt 0,5556 / 0,3806 / 29,57%. Chưa đủ căn cứ để dùng TTA cho camera.

## Chạy lại

Từ thư mục dự án, sau khi chuẩn bị dữ liệu gốc và T2. Trên máy chạy thử, terminal có ngưỡng mềm 2 GiB; dùng dịch vụ người dùng để tránh đọc lại dữ liệu liên tục. Các lần khởi động lỗi hoặc dừng giữa chừng không tính vào bảng. Ví dụ với G:

```bash
systemd-run --user --wait --pipe --collect --working-directory="$PWD" \
  -p MemoryMax=28G "$PWD/.venv/bin/python" scripts/train_focus.py G
.venv/bin/python scripts/evaluate_yolo.py --weights runs/t3/G/weights/best.pt \
  --data data/vehicle-detection-6c-t2/data.yaml --split val --square \
  --op-metrics --count-mape --output runs/t3/recheck_val.json
.venv/bin/python scripts/evaluate_yolo.py --weights runs/t3/G/weights/best.pt \
  --split test --square --op-metrics --count-mape --output runs/t3/recheck_test.json
```

Thay G bằng F, H hoặc I để đổi cấu hình. Khi đã có thư mục lượt học, dùng lại `best.pt` để chấm. Muốn thử TTA ở 800 với ngưỡng đếm 0,35, thêm `--tta --imgsz 800 --count-conf 0.35` vào lệnh chấm. Trọng số mới nằm cục bộ trong `runs/t3/`, được Git bỏ qua.

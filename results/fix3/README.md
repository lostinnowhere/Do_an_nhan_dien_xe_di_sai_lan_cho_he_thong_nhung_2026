# Nhật ký đánh giá mô hình và xử lý video

Xem [bảng kết quả](comparison.md) hoặc [bảng tính có số liệu từng lượt](../finetuning.xlsx). Các mã dưới đây dùng để tìm bản ghi trong [nhật ký CSV](../finetune-testing.csv), tên tệp và thư mục. Khi trình bày, dùng tên mô hình hoặc mô tả thí nghiệm ở cột bên phải.

## Chú giải mã trong hồ sơ

| Mã gốc | Ý nghĩa |
|---|---|
| `base` | Mô hình ban đầu: huấn luyện YOLO11n trong 30 vòng để nhận diện sáu loại xe, bắt đầu từ trọng số đã học trên bộ dữ liệu COCO. |
| `ft1` | Lần tinh chỉnh thứ nhất: học thêm 100 vòng trên 7.517 ảnh huấn luyện gốc. Đây là mô hình được chọn. |
| `ft2` | Lần tinh chỉnh thứ hai: từ mô hình đã chọn, học thêm 50 vòng trên 8.574 ảnh, gồm cả 1.057 ảnh xác thực. Chỉ mô tả kết quả trên tập kiểm thử. |
| `A`, `B`, `C` | Ba phương án khảo sát tốc độ học và tác động của 900 ảnh bổ sung, lưu trong nhóm thí nghiệm `T1`. |
| `D` | Phương án học thêm năm vòng từ mô hình đã chọn trên dữ liệu đã loại ảnh trùng. |
| `E` | Phương án đối chứng lưu trong hồ sơ cũ, không dùng để chọn mô hình hoặc trình bày kết quả. |
| `v2`, `T2`, `fix3` | Lần lượt chỉ bộ dữ liệu có ảnh bổ sung, đợt thử sau khi lọc trùng và thư mục tổng hợp kết quả. Đây là tên nội bộ. |
| `6c`, `ft`, `fp32` | Trong tên tệp: sáu loại xe, mô hình đã tinh chỉnh và định dạng số thực dấu phẩy động 32 bit (FP32). |
| `full`, `crop`, `wide` | Các tiền tố chỉ toàn khung hình, vùng bao hai làn mở rộng 5% hoặc 10% mỗi phía. Các số phía sau chỉ chiều cao × chiều rộng đầu vào; một số duy nhất chỉ đầu vào vuông. |

Trong nhật ký, `scope` cho biết phạm vi sử dụng: `project` là phép thử chính, `method` mô tả phương pháp, `check_only` chỉ kiểm tra chức năng và `archive_only` chỉ lưu lịch sử. `protocol` cho biết cách đo. Đây là các giá trị phân loại do dự án đặt ra, không phải thuật ngữ đánh giá chuẩn. Các bản ghi tốc độ vùng ảnh cũ trong nhật ký và `roi_comparison.csv` chỉ dùng để tra cứu lịch sử. Bảng tính dùng 21 lượt đo FP32 riêng cho phần so sánh vùng ảnh.

## 1. Dữ liệu và quá trình huấn luyện

- **Dữ liệu gốc:** 7.517 ảnh huấn luyện, 1.057 ảnh xác thực và 810 ảnh kiểm thử sau khi loại lớp xe ba bánh. Các nhãn `bicycle`, `bus`, `car`, `motorbike`, `truck`, `van` lần lượt là xe đạp, xe buýt, ô tô con, xe máy, xe tải và xe van.
- **Dữ liệu bổ sung:** 900 ảnh từ bộ dữ liệu giao thông MIO-TCD Localization, chỉ thêm vào tập huấn luyện. Giấy phép CC BY-NC-SA 4.0 yêu cầu ghi công, sử dụng phi thương mại và chia sẻ theo cùng điều kiện.
- **Lọc trùng:** [kết quả kiểm tra](audit.json) ghi nhận bốn ảnh xác thực có nội dung trùng với tập huấn luyện. Sau khi loại bốn ảnh xác thực và 16 mục huấn luyện (bốn mục trùng giữa hai tập, 12 mục lặp), còn 8.401 ảnh huấn luyện với 24.693 khung bao và 1.053 ảnh xác thực với 3.027 khung bao. So sánh mã băm SHA-256 chỉ phát hiện tệp giống hệt nhau. Chưa kiểm tra hết ảnh gần giống hoặc ảnh cùng phiên quay.

| Phương án | Cấu hình thực tế |
|---|---|
| Ban đầu | Bộ tối ưu AdamW, tốc độ học ban đầu 0,001 do phần mềm tự chọn; giá trị yêu cầu là 0,01. |
| Tinh chỉnh lần thứ nhất | Bộ tối ưu MuSGD, tốc độ học ban đầu 0,01 do phần mềm tự chọn; giá trị yêu cầu là 0,005. Tốc độ học giảm theo hàm côsin. |
| Tinh chỉnh lần thứ hai | AdamW, tốc độ học ban đầu 0,001. Trộn hai ảnh huấn luyện bằng phương pháp MixUp với xác suất 10%. |
| A | Dữ liệu gốc, AdamW, tốc độ học 0,001. |
| B | Như A, bổ sung 900 ảnh huấn luyện. |
| C | Như B, giảm tốc độ học ban đầu xuống 0,0003. |
| D | AdamW, tốc độ học ban đầu 0,00005, giảm theo hàm côsin đến 10% giá trị ban đầu. Giai đoạn khởi động kéo dài nửa vòng. Tắt ghép ảnh Mosaic và trộn ảnh MixUp. |

Ba phương án A, B và C đều học 40 vòng. Các lượt dùng ảnh đầu vào 640 × 640, mỗi lô 16 ảnh và giá trị khởi tạo bộ sinh số ngẫu nhiên là 42. Lần khởi động đầu tiên của D dừng trước vòng đầu vì thiếu bộ nhớ chia sẻ; lần hoàn tất dùng bốn tiến trình đọc dữ liệu, tắt bộ nhớ đệm ảnh. Xem [hồ sơ huấn luyện](training/).

## 2. Đánh giá khả năng phát hiện xe

Chỉ so sánh các mô hình dùng cùng tập ảnh, cách chuẩn bị ảnh, định dạng mô hình và ngưỡng đánh giá. Các tệp [xác thực ban đầu](../t1_comparison.json), [kiểm thử](../finetune_comparison.json) và [xác thực sau lọc](val/) thuộc các phép đo riêng.

- **Độ trùng khớp (IoU, Intersection over Union)** bằng diện tích phần giao chia cho diện tích phần hợp của hai khung bao. Khi tính F1, mỗi dự đoán chỉ được ghép với một nhãn cùng loại xe, ở ngưỡng tin cậy 0,25 và IoU từ 0,50.
- **Độ chính xác trung bình (AP)** tính từ đường cong biểu diễn tỷ lệ dự đoán đúng theo tỷ lệ phát hiện được. **mAP50** là trung bình AP của sáu loại xe ở IoU 0,50. **mAP50–95** lấy thêm trung bình qua 10 ngưỡng IoU từ 0,50 đến 0,95, bước 0,05.
- **F1** là trung bình điều hòa của tỷ lệ dự đoán đúng và tỷ lệ xe được phát hiện. Kết quả chung được tính từ tổng số lượt phát hiện đúng, phát hiện sai và bỏ sót trên cả sáu loại.
- **MAPE** là trung bình sai số phần trăm tuyệt đối khi đếm xe theo từng loại. Với mỗi loại, lấy độ chênh lệch tuyệt đối giữa số khung bao dự đoán và số nhãn chuẩn, chia cho số nhãn chuẩn. Tám bản ghi PyTorch cũ có số đếm riêng khác tổng số dự đoán khi ghép khung bao. Chưa xác định nguyên nhân; giữ riêng hai nguồn số liệu.

Phép đo sau lọc dùng định dạng trao đổi mô hình ONNX, ONNX Runtime và bộ xử lý trung tâm (CPU), với số thực dấu phẩy động 32 bit (FP32). Mỗi lượt xử lý một ảnh 640 × 640. Khi tính AP, ngưỡng tin cậy ban đầu là 0,001 và ngưỡng IoU để loại các khung bao trùng là 0,70.

**Quyết định:** giữ mô hình sau lần tinh chỉnh thứ nhất. Phương án D có mAP50 cao hơn 0,0015 nhưng sai số đếm cũng tăng 0,44 điểm phần trăm. Hai phương án có cùng mAP50–95 và F1 khi làm tròn đến bốn chữ số thập phân.

[Phân tích độ bất định](uncertainty.json) dùng 20.000 lần lấy mẫu lại theo ảnh, cùng danh sách ảnh cho các mô hình trong mỗi lần. Khoảng tin cậy 95% của F1 đối với mô hình đã chọn là [0,74384; 0,77421]. Khoảng này chỉ phản ánh biến thiên giữa các ảnh xác thực. Chưa đo ảnh hưởng của việc huấn luyện lại với các giá trị khởi tạo ngẫu nhiên khác nhau.

## 3. Chọn vùng ảnh để xử lý

Vùng quan tâm (ROI) là hình chữ nhật bao quanh hai làn trong [cấu hình mẫu](../../samples/lanes.json). Mỗi phía được mở rộng theo tỷ lệ chiều tương ứng của khung hình gốc, trong giới hạn ảnh. Khi mở rộng 5%, vùng ảnh rộng 303 và cao 331 điểm ảnh, từ tọa độ (282, 29) đến trước (585, 360). Hệ thống đưa tọa độ dự đoán về ảnh gốc trước khi gán làn và lưu video.

Phép đo ngày 28/12/2026 dùng mô hình đã chọn ở định dạng ONNX FP32, CPU Intel Core i7-12700, bốn luồng và cùng một video 736 khung hình. Bảy cấu hình chạy ba lượt, đảo thứ tự ở lượt thứ hai. Ngưỡng tin cậy là 0,25 và ngưỡng loại khung bao trùng là 0,50.

- So sánh toàn khung hình với vùng hai làn ở cùng đầu vào 640 × 640 để đánh giá tác động của việc cắt ảnh. Sau đó giữ vùng ảnh và thay đổi kích thước đầu vào.
- Tốc độ theo dõi (`track_fps`) tính từ 716 khung hình sau 20 khung hình khởi động. Tốc độ toàn quy trình (`e2e_fps`) bằng 736 chia tổng số giây, bao gồm khởi động, kiểm tra làn và lưu video.
- [Danh sách 27 vị trí](roi_probe_points.csv) gồm 24 vị trí xe máy và ba vị trí ô tô đánh dấu thủ công. Một vị trí được tính là khớp khi nằm trong khung bao của một xe đúng loại, đúng khung hình, đã gán làn, với dung sai ba điểm ảnh. Nếu có nhiều khung bao phù hợp, chọn khung có tâm gần nhất.
- Phương án mở rộng 5% mỗi phía với đầu vào cao 384, rộng 320 đạt 88,64 khung hình mỗi giây, gấp 2,19 lần mức 40,50 khi xử lý toàn khung hình. Cả hai khớp 19/27 vị trí nhưng bỏ sót những xe khác nhau. Mở rộng 10% đạt 93,87 khung hình mỗi giây và khớp 18/27 vị trí.

Chưa có nhãn cho tất cả xe và tất cả sự kiện trong video. Không thể dùng 27 vị trí hay số đoạn video để tính độ chính xác khi phát hiện xe đi sai làn. Tại thời điểm đo, ứng dụng vẫn mặc định xử lý toàn khung hình với tệp video; hiện tại ứng dụng luôn cắt ROI cho mọi nguồn.

Các tệp đo trên máy thử nghiệm nằm trong `runs/roi_fp32_report/`. Tệp `measurements.jsonl` lưu từng lượt; `environment.json` ghi cấu hình, phiên bản Git và mã băm của các tệp **tại thời điểm đo**. Khi đối chiếu mã nguồn sau khi sửa lời hiển thị, dùng phiên bản Git ghi trong tệp này. Các thư mục `runs/` chỉ có trên máy thực hiện thí nghiệm.

## 4. Video trực tiếp và video phát lại

Phép đo riêng dùng mô hình PyTorch sau lần tinh chỉnh thứ nhất và bộ xử lý đồ họa RTX 3060. Tốc độ giải mã cho biết số khung hình đọc được mỗi giây. Tốc độ xử lý cho biết số khung hình đã phân tích mỗi giây. Tỷ lệ xử lý bằng số khung hình đã phân tích chia cho số khung hình đã giải mã.

- **Camera trực tiếp:** trong 123,48 giây, hệ thống giải mã 3.770 khung hình và xử lý 3.642 khung hình (96,60%). Có 124 khung hình bị bỏ qua và bốn khung hình còn trong hàng đợi khi dừng đo. Thời gian chờ ở phân vị 95 là 135,12 mili giây, tính từ lúc giải mã tại máy. Chưa đo độ trễ từ camera đến màn hình.
- **Lưu video:** do giới hạn bộ nhớ, hệ thống bỏ qua 1.818 lượt lưu ảnh, kể cả ảnh của các trường hợp chưa đạt ngưỡng. Trong 21 đoạn video đã lưu có thể có đoạn thiếu hình ảnh. Trường `incomplete` đánh dấu tình trạng này. Số đoạn video không phải số vi phạm đã xác minh.
- **Phát lại:** bản ghi tại cổng trường Nguyễn Huệ dài 65,005 giây, có 1.950 khung hình giải mã và 1.300 ảnh khác nhau theo mã băm điểm ảnh. Phát theo mốc thời gian của video giúp kiểm tra lại cùng nội dung. Chạy tệp nhanh nhất có thể là một phép đo khác.
- **Nguồn mẫu:** ngày 27/12/2026, ba camera đang phát cung cấp lần lượt 598, 600 và 240 khung hình trong các lần kiểm tra ngắn. Nguồn thứ tư đã ngừng phát và có bản ghi. Xem [thông tin nguồn](live_source_checks/). Cấu hình làn ở Nguyễn Huệ chỉ dùng để thử tải.

Với luồng phát theo từng đoạn qua HTTP (HLS), bộ đọc cũ có lúc ngừng nhận hình trong 5,02 giây. Các lần thử 20 giây khi bật ghi hình đạt 0,814–1,118 khung hình mỗi giây với cách đọc mặc định và 29,028–29,277 khi dùng bộ đệm. Dữ liệu gốc nằm trong `old_loader.jsonl`, `old_offline.jsonl` và `capture.json`. Trong môi trường này, PyAV đọc được nguồn qua kết nối bảo mật khi OpenCV gặp lỗi xác minh chứng chỉ. Ứng dụng ưu tiên PyAV cho nguồn mạng và giữ OpenCV làm phương án dự phòng.

Chỉ có một lần đo camera trong khoảng 123 giây. Chưa thử tải liên tục 30 phút hoặc hai giờ, chưa gán nhãn sự kiện cho toàn bộ video và chưa đo trực tiếp trên Raspberry Pi 5.

## 5. Đối chiếu và chạy lại

`baseline_sha256.json` lưu mã băm các tệp gốc. Thư mục `training/` lưu cấu hình, nhật ký và kết quả theo vòng huấn luyện. Các bảng CSV lịch sử giữ nguyên mã và số đo để đối chiếu. Thư mục `runs/` cần được chuẩn bị riêng nếu chạy lại thí nghiệm.

Ví dụ đánh giá mô hình đã chọn trên tập xác thực sau lọc, khi đã có bộ dữ liệu tương ứng:

```bash
.venv/bin/python scripts/evaluate_yolo.py \
  --data data/vehicle-detection-6c-t2/data.yaml --split val --device cpu \
  --weights models/yolo11n_6c_ft_640.onnx --imgsz 640 --square --batch 1 --workers 2 \
  --conf 0.001 --iou 0.7 --op-metrics --count-mape --count-conf 0.25 \
  --output runs/xac-thuc-moi.json
```

Để thử vùng ảnh đã chọn trên web, xuất mô hình cho đầu vào cao 384 và rộng 320, sau đó đặt các biến môi trường trước khi khởi động máy chủ:

```bash
.venv/bin/python scripts/export_onnx.py --weights models/yolo11n_6c_ft.pt \
  --imgsz 384 320 --output runs/hai-lan-384x320.onnx
export WEB_WEIGHTS=runs/hai-lan-384x320.onnx WEB_DEVICE=cpu WEB_CONF=0.25
export WEB_ROI_PADDING=0.05 WEB_IMGSZ=384 WEB_INPUT_WIDTH=320
```

Tham số C++ tương ứng là `--roi-padding 0.05 --imgsz 384x320 --model runs/hai-lan-384x320.onnx`. Khi thử phát lại, dùng tệp nguồn và tệp cấu hình làn của cùng camera:

```bash
.venv/bin/python -m scripts.benchmark_live --replay runs/fix3_live_01/live.mkv \
  --lanes results/fix3/lanes_nguyen_hue_demo.json --out runs/t2_exp/replay_again
```

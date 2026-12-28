# Kết quả đánh giá mô hình và xử lý video

Phương pháp, điều kiện đo và giới hạn: [nhật ký thí nghiệm](README.md). Số liệu theo từng lượt: [bảng tính](../finetuning.xlsx) và [nhật ký CSV](../finetune-testing.csv).

**Thuật ngữ:** mAP là độ chính xác trung bình của mô hình phát hiện; mAP50 dùng ngưỡng giao trên hợp (IoU) bằng 0,50; mAP50–95 lấy trung bình qua 10 ngưỡng IoU từ 0,50 đến 0,95. F1 kết hợp tỷ lệ dự đoán đúng và tỷ lệ phát hiện được. MAPE là sai số phần trăm tuyệt đối trung bình khi đếm khung bao theo loại xe. Các chỉ số mAP và F1 càng cao càng tốt; MAPE càng thấp càng tốt.

## Đánh giá trên tập kiểm thử

Ba mô hình được đánh giá trên cùng 810 ảnh và 2.276 khung bao gán nhãn bằng PyTorch. F1 dùng ngưỡng tin cậy 0,25.

| Mô hình | mAP50 | mAP50–95 | F1 | Sai số đếm theo loại xe (MAPE) |
|---|---:|---:|---:|---:|
| Ban đầu | 0,5391 | 0,3640 | 0,7162 | 34,19% |
| Lần tinh chỉnh thứ nhất | 0,5438 | 0,3779 | 0,7282 | 30,59% |
| Lần tinh chỉnh thứ hai | 0,5264 | 0,3750 | 0,7225 | 29,08% |

Lần tinh chỉnh thứ hai đã dùng ảnh xác thực để học. Vì vậy, kết quả của lần này chỉ được trình bày trên tập kiểm thử, không dùng để chọn mô hình.

## Đánh giá lại trên tập xác thực đã lọc

Hai mô hình chạy bằng ONNX Runtime trên bộ xử lý trung tâm, với số thực dấu phẩy động 32 bit (FP32), đầu vào 640 × 640. Cùng tập gồm 1.053 ảnh và 3.027 khung bao. Ngưỡng tin cậy để tính F1 và MAPE là 0,25.

| Mô hình | mAP50 | mAP50–95 | F1 | MAPE |
|---|---:|---:|---:|---:|
| Lần tinh chỉnh thứ nhất | 0,6393 | 0,4184 | 0,7591 | 5,11% |
| Học thêm năm vòng từ mô hình đã chọn | 0,6408 | 0,4184 | 0,7591 | 5,55% |

Học thêm năm vòng làm tăng mAP50 0,0015, nhưng sai số đếm cũng tăng 0,44 điểm phần trăm. Hai mô hình có mAP50–95 và F1 bằng nhau khi làm tròn đến bốn chữ số. Chưa đủ căn cứ để thay mô hình đã chọn.

## Thử nghiệm vùng ảnh

Đo lại bằng ONNX FP32, CPU Intel Core i7-12700 và bốn luồng xử lý. Mỗi cấu hình chạy ba lượt trên cùng video dài 736 khung hình. Các giá trị là trung vị ba lượt; tốc độ toàn quy trình bao gồm khởi động, kiểm tra làn và lưu video. Kích thước đầu vào ghi theo chiều cao × chiều rộng.

| Vùng ảnh và phần mở rộng mỗi phía | Đầu vào | Suy luận (mili giây) | Phân vị 95 mỗi khung hình (mili giây) | Theo dõi (khung hình/giây) | Toàn quy trình (khung hình/giây) | Vị trí khớp / 27 | Đổi mã theo dõi | Đoạn video |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Toàn khung hình | 640 × 640 | 20,34 | 24,52 | 42,28 | 40,50 | 19 | 1 | 4 |
| Hai làn, mở rộng 5% | 640 × 640 | 20,47 | 25,26 | 41,50 | 39,03 | 19 | 1 | 9 |
| Hai làn, mở rộng 5% | 416 × 416 | 9,25 | 12,87 | 82,44 | 69,21 | 19 | 1 | 8 |
| Hai làn, mở rộng 5% | 384 × 352 | 7,38 | 10,91 | 99,41 | 82,68 | 16 | 0 | 7 |
| Hai làn, mở rộng 5% | 384 × 320 | 6,81 | 10,16 | 105,59 | 88,64 | 19 | 1 | 9 |
| Hai làn, mở rộng 5% | 416 × 352 | 8,02 | 11,57 | 93,05 | 74,27 | 18 | 1 | 13 |
| Hai làn, mở rộng 10% | 384 × 320 | 6,77 | 9,96 | 106,14 | 93,87 | 18 | 1 | 7 |

Mở rộng 5% mỗi phía, đầu vào 384 × 320, đạt tốc độ toàn quy trình gấp 2,19 lần so với xử lý toàn khung hình. Hai cấu hình khớp cùng 19 vị trí nhưng không nhất thiết nhận ra cùng xe. Bộ đánh dấu chỉ có 27 vị trí dương, không có nhãn âm hoặc nhãn sự kiện toàn video. Không thể suy ra độ chính xác phát hiện vi phạm hoặc kết luận cấu hình nhanh nhất đáng tin cậy hơn. Với tệp video, ứng dụng vẫn mặc định xử lý toàn khung hình.

## Video trực tiếp và phát lại

| Nguồn video | Thời lượng (giây) | Giải mã (khung hình/giây) | Xử lý (khung hình/giây) | Tỷ lệ khung hình đã xử lý | Thời gian chờ phân vị 95 (mili giây) | Khung hình bị bỏ | Lượt lưu ảnh bị bỏ | Đoạn video |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bản ghi phát theo thời gian | 65,43 | 29,80 | 27,32 | 91,69% | 55,88 | 162 | 264 | 15 |
| Camera trực tiếp | 123,48 | 30,53 | 29,49 | 96,60% | 135,12 | 124 | 1.818 | 21 |
| Bản phát lại đã căn vùng hai làn | 61,69 | 11,93 | 11,35 | 95,11% | 7,18 | 36 | 117 | 8 |

Camera trực tiếp được đo một lần trên GPU RTX 3060. Hàng đợi còn bốn khung hình khi kết thúc. Do bộ nhớ giới hạn, một số ảnh bằng chứng không được lưu và video đầu ra có thể thiếu khung hình. Số đoạn video là đầu ra của phần mềm, không phải số trường hợp vi phạm đã xác minh.

## Giới hạn

- Chưa có video gán nhãn toàn đoạn để đánh giá chính xác và độ bao phủ sự kiện đi sai làn.
- Các vị trí dùng so sánh vùng ảnh được chọn thủ công trên một video; chưa đủ để đánh giá khả năng phát hiện xe trên mọi tình huống.
- Tốc độ đo trên máy tính không đại diện cho Raspberry Pi 5. Chưa đo trực tiếp trên thiết bị này.
- Thử nghiệm camera trực tiếp chỉ kéo dài khoảng 123 giây. Chưa kiểm tra thời gian chạy dài, nhiệt độ hoặc điện năng.

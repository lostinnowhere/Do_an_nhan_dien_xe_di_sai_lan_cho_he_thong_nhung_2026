# Tài liệu trình bày hệ thống hỗ trợ rà soát trường hợp nghi vấn đi sai làn

**Ôn trước buổi báo cáo:** mở [Câu hỏi thuyết trình](cau-hoi-thuyet-trinh.html) bằng trình duyệt. Xem [hướng dẫn chạy, quy tắc và căn cứ pháp lý](../README.md) khi cần tra cứu.

## Quy trình xử lý

1. Người dùng xác định hai làn ở phần đường bên phải trên hình ảnh từ camera.
2. Mô hình YOLO11n phát hiện và phân loại phương tiện.
3. Thuật toán ByteTrack theo dõi từng xe qua các khung hình.
4. Hệ thống đối chiếu loại xe với quy định của làn và gắn cờ trường hợp nghi vấn.
5. Người dùng xem lại đoạn video và bảng kết quả để kiểm tra từng trường hợp.

| Bố cục | Sơ đồ có thể chỉnh sửa | Ảnh chèn vào tài liệu | Xem trước |
|---|---|---|---|
| Ngang, dùng khi trình chiếu | [SVG](diagrams/so-do-khoi-ppt.svg) | [PNG](diagrams/so-do-khoi-ppt.png) | [Quy trình](workflow.html) |
| Dọc, tỷ lệ 2:3 | [SVG](diagrams/so-do-khoi-doc.svg) | [PNG](diagrams/so-do-khoi-doc.png) | [Sơ đồ dọc](block_diagram_2_3.html) |

## Giả lập phần cứng ARM64 bằng QEMU

Máy chủ Intel Core i7-12700 chạy QEMU 11 để tạo máy ảo ARM64 với bốn CPU ảo Cortex-A76 và 4 GB RAM. Trong máy ảo, chương trình C++17 dùng OpenCV và ONNX Runtime để phát hiện xe trong video mẫu. [Cấu hình và cách chạy thử](../README.md#arm64).

| Bố cục | Sơ đồ có thể chỉnh sửa | Ảnh chèn vào tài liệu |
|---|---|---|
| Trình chiếu 16:9 | [SVG](diagrams/gia-lap-arm64-ppt.svg) | [PNG](diagrams/gia-lap-arm64-ppt.png) |
| Báo cáo 2:3 | [SVG](diagrams/gia-lap-arm64-doc.svg) | [PNG](diagrams/gia-lap-arm64-doc.png) |

QEMU kiểm tra khả năng chạy phần mềm trên ARM64. Tốc độ xử lý, bộ xử lý đồ họa (GPU), chân kết nối (GPIO) và giao diện camera (CSI) cần được kiểm tra trên Raspberry Pi 5 thật.

## Cách giải thích biểu đồ

- **Một trang trình chiếu:** [Biểu đồ tổng hợp 16:9](charts/finetune_roi.png) · [SVG chỉnh sửa được](charts/finetune_roi.svg). Bên trái đo phát hiện xe trên ảnh; bên phải đo tốc độ xử lý video.
- [Tinh chỉnh YOLO11n](charts/finetune_yolo11n.png): các cột cho biết mức thay đổi tương đối so với mô hình ban đầu trên 810 ảnh kiểm thử. mAP đánh giá chất lượng phát hiện trung bình theo loại xe. F1 kết hợp tỷ lệ dự đoán đúng và tỷ lệ xe được phát hiện. Riêng sai số đếm xe (MAPE), biểu đồ thể hiện **mức giảm sai số**. Vì vậy, cột dương luôn biểu thị sự cải thiện.
- [Tốc độ xử lý video](charts/roi_optimization.png): khi cắt vùng ảnh bao hai làn, mở rộng 5% mỗi phía **và giảm đầu vào từ 640 × 640 xuống 384 × 320**, tốc độ tăng từ 40,50 lên 88,64 khung hình mỗi giây. Hai phương án cùng khớp 19 trong 27 vị trí đánh dấu, nhưng bỏ sót những xe khác nhau. Chưa đủ dữ liệu để kết luận về độ chính xác khi phát hiện xe đi sai làn.

Xem [bảng tính gốc](../results/finetuning.xlsx) và [chú giải mã thí nghiệm](../results/fix3/README.md). Khi trình bày, dùng tên mô hình và mô tả cấu hình; chỉ dùng mã trong tệp khi cần đối chiếu dữ liệu.

## Tạo lại sơ đồ

Chạy từ thư mục gốc của dự án. Tùy chọn `--diagrams-only` chỉ cập nhật sơ đồ và trang xem trước, giữ nguyên mẫu báo cáo và mẫu trình chiếu của trường. Khi tạo lại, các sơ đồ lấy màu sắc và phông chữ từ [giao diện web](../webapp/static/style.css). Các tệp SVG và PNG có thể dùng độc lập.

```bash
.venv/bin/python -m pip install python-docx python-pptx cairosvg
.venv/bin/python scripts/build_project_documents.py --diagrams-only
```

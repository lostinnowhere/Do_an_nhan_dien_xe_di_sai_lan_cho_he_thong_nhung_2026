# Phát hiện xe có dấu hiệu đi sai làn trong video giao thông

Hệ thống giúp người xem tìm nhanh những đoạn video cần kiểm tra. Người dùng vẽ hai làn trên hình ảnh từ camera. YOLO11n phát hiện và phân loại xe, ByteTrack theo dõi từng xe qua nhiều khung hình. Khi xe đi đúng hướng quan sát nhưng ở làn không dành cho loại xe đó đủ lâu, hệ thống lưu đoạn video và ghi kết quả vào bảng CSV.

**Phạm vi hiện tại:** chỉ xét hai làn đã vẽ ở **phần đường bên phải**, theo hướng từ dưới lên trong ảnh mẫu. YOLO chỉ nhận ảnh cắt từ vùng bao hai làn; quy tắc sai làn chỉ áp dụng trong hai đa giác này. Hệ thống chưa tự đọc biển báo, nhận diện vạch kẻ, đo tốc độ hay phát hiện ngược chiều. Mỗi đoạn là một nghi vấn cần người xem kiểm tra.

**Chuẩn bị thuyết trình:** [71 câu hỏi và trả lời](docs/cau-hoi-thuyet-trinh.html) · [Giả lập phần cứng](docs/cau-hoi-thuyet-trinh.html#gia-lap) · [Sơ đồ quy trình](docs/workflow.html) · [Biểu đồ tổng hợp](docs/charts/finetune_roi.png) · [Tài liệu trình chiếu](docs/README.md). Thành viên mới có thể bắt đầu với hai chủ đề “Kiến thức nền”, sau đó ôn theo chương 1, 3, 4 và 6 của bài giảng. Chỉ cần gửi tệp `cau-hoi-thuyet-trinh.html` cho các thành viên. Tệp đã nhúng hình minh họa và mở được ngoại tuyến trên trình duyệt máy tính hoặc điện thoại.

| Mục đích | Tra cứu |
|---|---|
| Chạy thử | [Cài đặt và sử dụng](#chay-thu) · [Xử lý sự cố](#su-co) |
| Hiểu cách hoạt động | [Làn và điều kiện đánh dấu](#lan) · [Video trực tiếp](#truc-tiep) · [Máy chủ, API và CSV](#api) |
| Đọc số liệu | [Kết quả và giới hạn](#ket-qua) · [Dữ liệu và huấn luyện](#du-lieu) · [Phương pháp đo](results/fix3/README.md) |
| Chạy trên kiến trúc khác | [Chương trình C++](#cpp) · [Máy ảo ARM64](#arm64) |
| Kiểm tra và đối chiếu | [Kiểm thử](#kiem-thu) · [Căn cứ pháp lý](#phap-ly) · [Cấu trúc thư mục](#thu-muc) |

<a id="chay-thu"></a>
## Chạy thử trên trình duyệt

Video mẫu, cấu hình làn và mô hình đã có sẵn. Chạy lệnh từ thư mục gốc của dự án. Chọn một trong hai cách:

**Docker Compose (CPU)**

```bash
docker compose build web
docker compose up web
```

**Cài trực tiếp trên Linux**

Cần Python từ phiên bản 3.11, FFmpeg và các thư viện hệ thống mà OpenCV yêu cầu:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

Docker dùng bộ xử lý trung tâm (CPU). Khi cài trực tiếp, ứng dụng tự chọn bộ xử lý đồ họa (GPU) nếu máy hỗ trợ CUDA. Mặc định ứng dụng dùng mô hình sau lần tinh chỉnh thứ nhất, với ngưỡng tin cậy 0,20. Có thể đổi đường dẫn mô hình bằng `WEB_WEIGHTS` và ngưỡng tin cậy bằng `WEB_CONF`.

Docker không đặt hạn mức CPU. Mặc định dùng sáu luồng suy luận PyTorch (`WEB_CPU_THREADS=6`), luồng riêng để vẽ hình và luồng riêng để xuất clip. Số luồng nhiều hơn không luôn nhanh hơn; có thể đổi bằng `WEB_CPU_THREADS=8 docker compose up -d web` rồi so sánh trên cùng nguồn. Biến này cũng dùng được khi chạy trực tiếp; bỏ trống hoặc đặt `0` để giữ cách chọn số luồng của thư viện. Thiết lập không đổi mô hình, độ phân giải hay ngưỡng nhận dạng.

### Từ video đến kết quả

1. Mở <http://127.0.0.1:8000>. Chọn **Chạy video mẫu** để dùng `samples/20221003-115037.mp4`. Có thể kéo thả MP4, MOV, AVI, MKV hoặc WebM (mặc định tối đa 200 MB), hoặc chọn camera đang phát. Bấm **Kiểm tra lại** để cập nhật trạng thái nguồn.
2. Trong **Vẽ làn đường**, kéo bốn góc hình thang bao hai làn bên phải. Căn hai điểm trên đường chia làn theo vạch thực tế. **Đặt lại** khôi phục vị trí gợi ý.
3. Trong **Cài đặt xử lý**, giữ ngưỡng tối thiểu 10 để thử. Đặt số khung hình tối đa là `0` để xử lý hết tệp. Bấm **Xác nhận làn và chạy**. Nguồn trực tiếp chạy đến khi dừng hoặc rời trang.
4. Với cả video mẫu, tệp tải lên, bản ghi và nguồn trực tiếp, vùng vẽ làn chuyển sang hình ảnh đang phân tích. Khung xanh lá hiển thị mã và loại xe đang theo dõi. Khung đỏ là lượt đã đánh dấu với nguồn trực tiếp, hoặc tạm đánh dấu với bản ghi. Với nguồn YouTube trực tiếp, nút **Xem nguồn trực tiếp** chuyển sang trình phát gốc để xem hoặc điều khiển, rồi **Xem khung phân tích** để quay lại; việc chuyển qua lại không dừng phiên phân tích. Số liệu và bảng kết quả cập nhật trong khi xử lý. Có thể xem từng đoạn trong **Đoạn video cần xem lại** ngay khi xuất xong.
5. Khi phiên hoàn tất, chọn **Tải bảng tổng hợp (.csv)**. Tải kết quả cần giữ trước khi rời trang. Muốn ngắt phiên, bấm **Dừng**, chờ **Đã dừng**, rồi chọn **Chạy phiên mới**. Trình duyệt cũng gửi yêu cầu dừng khi rời trang.

Tắt máy chủ bằng `Ctrl+C` hoặc `docker compose down`. Kết quả web nằm trong `web_runs/` khi chạy trực tiếp và trong ổ lưu trữ `laneguard_runs` của Docker Compose.

<a id="lan"></a>
## Cách xác định làn và đánh dấu đoạn video

### Cấu hình theo camera

Mỗi làn trong [tệp cấu hình](samples/lanes.json) gồm tên (`name`) và danh sách đỉnh (`points`) của đa giác bao quanh làn. Mỗi đỉnh có tọa độ `[x, y]` tính bằng điểm ảnh từ góc trên bên trái. Trục ngang tăng về bên phải, trục dọc tăng xuống dưới. Cấu hình mẫu dùng khung hình rộng 640 và cao 360 điểm ảnh.

| Vị trí trong video mẫu | Tên làn | Loại xe mặc định và nhãn mô hình |
|---|---|---|
| Làn 1, sát lề phải | `lane_1` | Xe máy (`motorbike`), xe đạp (`bicycle`) |
| Làn 2, liền kề bên trái | `lane_2` | Ô tô con (`car`), xe buýt (`bus`), xe tải (`truck`), xe van (`van`) |

Trường `allowed_classes` thay thế danh sách mặc định của từng làn. Ví dụ, `"allowed_classes": ["bus"]` dành riêng làn đó cho xe buýt. Cần đối chiếu với biển báo và vạch kẻ đường khi thiết lập. Nếu camera thay đổi góc quay, cần căn lại các đỉnh.

### Điều kiện ghi nhận

Điểm đại diện cho xe là trung điểm cạnh dưới của khung bao (`bottom_x`, `bottom_y`). Điểm nằm trong đa giác nào thì hệ thống gán xe vào làn đó. Xe có điểm đại diện ngoài cả hai làn bị loại khỏi kết quả: không hiện trên hình xem trước, không ghi vào CSV và không bị đánh dấu.

Ứng dụng web chỉ xét xe đi từ dưới lên trên trong hai làn đã vẽ. Tung độ điểm đại diện phải giảm hơn `20 × chiều cao khung hình / 360` điểm ảnh trong cùng chuỗi sai làn. Ví dụ, ngưỡng là 20 điểm ảnh với video 360p và 40 điểm ảnh với video 720p.

- **Video đã ghi:** xét độ dịch chuyển từ đầu đến cuối mỗi chuỗi cùng mã xe, loại xe và làn đường. Chuỗi phải có ít nhất `min_frames` khung hình liên tiếp (mặc định 10). Thiếu khung hình sẽ tách chuỗi.
- **Video trực tiếp trên web:** cần ít nhất ba lần quan sát, đủ độ dịch chuyển và đủ thời gian ở làn không phù hợp. Thời gian tối thiểu tính bằng `min_frames / 25` giây, mặc định 0,4 giây. Hệ thống kết thúc chuỗi khi khoảng cách giữa hai lần quan sát vượt 0,5 giây, thời gian không tăng, nguồn kết nối lại hoặc nhận định về xe thay đổi.

Với video đã ghi, số lượt hiển thị có thể giảm nếu xe đổi hướng khiến độ dịch chuyển không còn đủ lớn. Khi chuỗi kết thúc, hệ thống chỉ giữ đoạn đạt điều kiện, gồm cả những khung đầu tiên của chuỗi. Khi bấm **Dừng**, các đoạn đã hoàn tất vẫn xem được, các chuỗi đang theo dõi bị hủy.

Mỗi đoạn được đánh dấu là một trường hợp cần kiểm tra. Mã theo dõi có thể đổi sau khi xe bị che khuất. Hệ thống không tự đọc biển báo hay xác minh hành vi vi phạm.

**Ví dụ:** xe máy có mã 12 đi lên hơn 20 điểm ảnh, nằm trong `lane_2` suốt các khung 41–50 của tệp mẫu. Với quy tắc mặc định, 10 khung liên tiếp này đủ để lưu một đoạn. Nếu mất dấu ở khung 46 thì hai chuỗi 41–45 và 47–50 đều chưa đủ dài.

**Thử nghiệm:** đặt `WEB_CLASS_VOTE=1` để chọn loại xe theo đa số trong ba khung liên tiếp cùng mã. Nếu ba nhãn khác nhau, dùng nhãn mới nhất. Tùy chọn này mặc định tắt. Khi bật, `raw_class_name` và `confidence` lưu nhãn và độ tin cậy gốc, còn `class_name` là nhãn dùng để xét làn.

<a id="truc-tiep"></a>
## Nguồn video và bộ đệm

- Máy chủ dùng `yt-dlp` để kiểm tra nguồn YouTube. Bạn có thể chọn nguồn đang phát, **BẢN GHI** hoặc **NGOẠI TUYẾN**. Nếu không tìm thấy bản ghi, máy chủ thử mở liên kết gốc. Bản ghi dùng giới hạn khung hình như video tải lên (`0` để xử lý hết).
- Nút **Dừng** gửi yêu cầu dừng phiên. Khi rời trang, trình duyệt cũng gửi yêu cầu này. Với camera trực tiếp, giao diện đặt `max_frames=0` để không giới hạn số khung hình.
- Chính sách bảo mật nội dung chỉ cho phép nhúng video YouTube trên trang chính. Máy chủ không cho nhúng khung nội dung trên đường dẫn `/static/`.

### Xem hình ảnh đang phân tích

Với bản ghi, máy chủ phân tích lần lượt từng khung hình ở tốc độ của máy, kể cả khi xử lý nhanh hơn tốc độ phát gốc. Với nguồn trực tiếp, hình hiển thị lấy từ đúng khung đã được YOLO và bộ quy tắc xử lý, không phải từ trình phát YouTube độc lập.

Trình duyệt nhận hình mới nhất qua MJPEG (tối đa 30 hình/giây, cạnh dài tối đa 960 điểm ảnh) và cập nhật số liệu khoảng mỗi giây. Luồng vẽ chỉ giữ một khung chờ mới nhất; mạng hoặc trình duyệt chậm không chặn suy luận và không làm mất hình trong bằng chứng. Giới hạn hình xem trước không đổi cách đọc nguồn hay chất lượng clip. Các trường `preview_frames`, `preview_fps`, `preview_mean_ms` trong `metrics` đo số hình đã vẽ, tốc độ vẽ và thời gian vẽ trung bình. FPS thực tế phụ thuộc tốc độ nguồn và suy luận; không tạo khung hình giả để đạt 30 FPS.

Các đoạn cần kiểm tra được xuất ở luồng nền sau khi xác nhận. Tệp CSV có thể tải khi phiên hoàn tất.

### Chọn độ phân giải khi phân tích YouTube trực tiếp

Trình phát YouTube dưới lớp vẽ làn tự điều chỉnh chất lượng. Khi người dùng xác nhận làn, máy chủ chọn riêng luồng phân tích dựa trên kích thước khung vẽ và tọa độ hai làn. Nếu dùng làn mẫu, máy chủ lấy kích thước tham chiếu từ cấu hình.

Với từng độ phân giải có sẵn đến 1920 × 1080, máy chủ quy đổi tọa độ làn sang điểm ảnh của luồng đó. Vùng quan tâm (ROI) là hình chữ nhật bao cả hai làn, mặc định mở rộng mỗi phía 5% theo chiều tương ứng của khung hình, giới hạn ở mép ảnh. Có thể đặt tỷ lệ bằng `WEB_ROI_PADDING`, kể cả `0` để cắt sát hai làn.

YOLO giữ tỷ lệ ảnh và thêm viền khi cần. Hệ số co giãn là `min(rộng đầu vào / rộng ROI, cao đầu vào / cao ROI)`. Máy chủ chọn luồng ít điểm ảnh nhất có hệ số không quá 1. Nếu mọi luồng đều cần phóng to, máy chủ chọn luồng có hệ số nhỏ nhất. Ví dụ, ROI 665 × 437 đã đủ cho đầu vào 640 × 640 vì chiều rộng sẽ thu về 640. Kích thước đầu vào theo `WEB_IMGSZ` và `WEB_INPUT_WIDTH` nếu có. Độ phân giải được giữ cố định trong phiên để tọa độ làn, kết quả và đoạn video khớp nhau.

Mọi nguồn (YouTube trực tiếp, bản ghi, tệp tải lên) đều chỉ cắt ROI trước khi đưa vào YOLO. Đặt `WEB_ROI_PADDING` để đổi tỷ lệ mở rộng, kể cả `0` để cắt sát hai làn. Để thử đúng kích thước 384 × 320, cần cả mô hình và cấu hình đầu vào tương ứng. Xem [hướng dẫn và điều kiện đo tốc độ](results/fix3/README.md).

### Bộ đệm khi phân tích trực tiếp

Với YouTube và nguồn HLS, bộ đọc PyAV trên máy chủ nạp trước **4 giây video nén**. Ví dụ, với nguồn 30 khung hình/giây, bộ đệm thường chứa khoảng 120 khung hình ở dạng nén. Máy chủ giải mã theo mốc thời gian trình chiếu (PTS), giữ tối đa bốn khung hình đã giải mã trong hàng đợi. Trình phát YouTube trên giao diện vẫn tự điều chỉnh chất lượng và phát độc lập.

Khi mạng gián đoạn, máy chủ tiếp tục xử lý phần video đã nhận. Nếu bộ đệm cạn, máy chủ chờ nạp lại trước khi tiếp tục. Bốn giây là thời lượng video dự trữ; độ trễ thực tế còn phụ thuộc vào nguồn phát, tốc độ mạng và máy xử lý. Bộ đệm không thể khôi phục khung hình bị mất từ nguồn. Trường `video.buffer_sec` trong `meta.json` cho biết thời lượng đệm mục tiêu; giá trị `0` cho biết bộ đọc không dùng bộ đệm này.

**Bộ đệm RAM để xuất clip** giữ tối đa **60 giây** khung hình đã xử lý, dùng chung cho mọi xe trong phiên. Khi một lượt đã xác nhận kết thúc, máy chủ xuất các khung hình của lượt đó thành MP4 ở luồng nền. Ảnh đang chờ xuất vẫn tính vào giới hạn **12 GiB** dữ liệu ảnh. RAM được cấp dần theo lượng ảnh thực tế. Ở 30 FPS, một phút ảnh màu 720p cần khoảng 4,63 GiB, còn 1080p cần khoảng 10,43 GiB. Mô hình, bộ giải mã và bộ mã hóa cần thêm RAM.

Có thể đặt `WEB_EVIDENCE_CACHE_SEC` (mặc định `60`) và `WEB_EVIDENCE_CACHE_MIB` (mặc định `12288`) khi chạy trực tiếp hoặc qua Docker Compose. Hãy giảm giới hạn nếu máy hoặc container ít RAM. Thời lượng giữ ảnh của từng xe tính từ lần quan sát gần nhất, không tính khoảng chờ mất dấu. Khi quá thời lượng, lượt có thể thiếu ảnh đầu. Nếu toàn bộ bộ nhớ ảnh đang được các xe hoặc tác vụ xuất clip sử dụng, ảnh mới có thể không lưu được. Trong `meta.json`, `dropped_evidence_total` đếm số khung thiếu cộng dồn theo từng lượt đã xác nhận; `dropped_inference_total` đếm khung bị bỏ trước khi phân tích.

Quá trình phân tích tiếp tục trong khi bộ mã hóa xuất clip. Khi dừng phiên, máy chủ chờ xuất xong các clip còn lại. Dữ liệu quan sát trước khi xác nhận được giữ riêng để ghi đủ bảng CSV chi tiết. Nếu dữ liệu chờ của một xe vượt 256 KiB, chương trình chuyển các dòng đó sang tệp tạm và đóng tệp khi xác nhận hoặc kết thúc lượt.

<a id="api"></a>
## Máy chủ và kết quả đầu ra

### Thành phần

| Tệp trong `webapp/` | Vai trò |
|---|---|
| `main.py` | Tiếp nhận yêu cầu, kiểm tra dữ liệu và gửi kết quả bằng FastAPI |
| `jobs.py` | Xếp hàng, chạy lần lượt từng phiên, tiếp nhận yêu cầu dừng và lưu trạng thái |
| `sources.py` | Đọc danh sách camera, kiểm tra trạng thái nguồn YouTube và tìm địa chỉ luồng video |
| `capture.py` | Đọc video trực tiếp, quản lý hàng đợi và kết nối lại khi nguồn bị gián đoạn |
| `inference.py` | Chọn vùng ảnh, phát hiện và theo dõi xe, quy đổi tọa độ về ảnh gốc |
| `pipeline.py` | Xử lý video đã ghi, xác định làn và lưu kết quả |
| `recording.py` | Cập nhật số liệu và xuất từng đoạn của bản ghi |
| `preview.py` | Vẽ khung hình trên luồng riêng cho cả nguồn trực tiếp và bản ghi |
| `live.py` | Kiểm tra thời gian quan sát và lưu đoạn video trực tiếp |
| `config.py` | Đọc cấu hình từ các biến môi trường có tiền tố `WEB_` |
| `static/` | Giao diện người dùng viết bằng HTML, CSS và JavaScript |

### Giao diện lập trình ứng dụng (API)

Trong các địa chỉ dưới đây, `{id}` là mã phiên xử lý và `{file}` là tên tệp do máy chủ trả về.

| Yêu cầu | Chức năng |
|---|---|
| `GET /healthz` | Kiểm tra máy chủ đang hoạt động |
| `GET /api/sample-video` | Phát video mẫu để căn làn |
| `GET /api/config` | Đọc cấu hình làn và giới hạn tải video lên |
| `GET /api/sources` | Lấy danh sách nguồn video mẫu |
| `GET /api/live-status?url=…` | Kiểm tra một địa chỉ trong danh sách nguồn mẫu |
| `POST /api/jobs` | Tải tệp video lên hoặc gửi địa chỉ nguồn qua trường `source` |
| `POST /api/jobs/sample` | Xử lý video mẫu |
| `GET /api/jobs/{id}` | Xem trạng thái, tiến độ, số liệu và các đoạn video đã ghi |
| `GET /api/jobs/{id}/preview.mjpg` | Xem khung hình đang phân tích khi phiên trả về `preview_url`. Lượt có `provisional: true` đang chờ xác nhận. |
| `DELETE /api/jobs/{id}` | Xóa phiên và dữ liệu liên quan khi trạng thái cho phép |
| `POST /api/jobs/{id}/cancel` | Yêu cầu dừng phiên |
| `GET /api/jobs/{id}/clips/{file}` | Xem đoạn video đã ghi xong |
| `GET /api/jobs/{id}/thumbs/{file}` | Xem ảnh thu nhỏ của đoạn video |
| `GET /api/jobs/{id}/summary.csv` | Tải bảng tổng hợp khi phiên hoàn tất |
| `GET /api/jobs/{id}/detail.csv` | Tải bảng chi tiết khi phiên hoàn tất |

Trường `lanes_json` chứa cấu hình làn do người dùng vẽ. Hai trường `lanes_width` và `lanes_height` cho biết chiều rộng và chiều cao khung vẽ để máy chủ quy đổi tọa độ sang kích thước video. Khi không nhận được cấu hình riêng, máy chủ dùng `samples/lanes.json`.

Phiên xử lý lần lượt chuyển qua trạng thái chờ (`queued`), đang chạy (`running`) và hoàn tất (`done`). Khi người dùng yêu cầu dừng, phiên có thể chuyển sang đang dừng (`cancelling`) rồi đã dừng (`cancelled`). Trạng thái `error` cho biết đã xảy ra lỗi.

### Đọc bảng kết quả

Tệp CSV (tệp dữ liệu phân tách bằng dấu phẩy) lưu dữ liệu theo hàng. Bảng chi tiết ghi từng lần quan sát. Bảng tổng hợp nhóm theo mã theo dõi và loại xe đối với video đã ghi; với video trực tiếp, mỗi hàng ứng với một đoạn được đánh dấu.

| Trường hoặc giá trị | Ý nghĩa |
|---|---|
| `track_id`, `class_name` | Mã theo dõi và loại xe. Mã chỉ có ý nghĩa trong lần chạy tương ứng. |
| `frame`, `first_frame`, `last_frame` | Số thứ tự khung hình hiện tại, đầu tiên và cuối cùng |
| `lane_name`, `lanes_used` | Làn tại thời điểm quan sát và danh sách làn đã ghi nhận |
| `wrong_lane` | Loại xe không thuộc danh sách được phép đi trên làn đang xét |
| `confirmed_violation` | Chuỗi quan sát đã đạt ngưỡng do phần mềm đặt ra |
| `run_id`, `event` | Mã chuỗi quan sát và số thứ tự đoạn được đánh dấu |
| `violation_frames`, `violation_runs` | Số khung hình được đánh dấu và số chuỗi riêng biệt |
| `frames`, `first_pts`, `last_pts` | Số lần quan sát và mốc thời gian đầu, cuối của đoạn video trực tiếp |
| `incomplete`, `evidence` | Cảnh báo thiếu khung hình và trạng thái lưu video |

Các biến `WEB_SAMPLE_VIDEO`, `WEB_DEFAULT_LANES`, `WEB_SOURCES_FILE` lần lượt thay đường dẫn đến video, cấu hình làn và danh sách camera trong `samples/`. Dùng `WEB_RUNS_DIR` để đổi nơi lưu phiên. Xem [giá trị mặc định](webapp/config.py).

<a id="ket-qua"></a>
## Kết quả chính

### Tinh chỉnh mô hình

Xem thêm [thử nghiệm ưu tiên xe tải và xe van](results/t3/README.md), [thông số từng lượt kèm kết quả](results/t3/comparison.csv) và [thử nghiệm tăng mAP](results/t4/README.md). Các bảng dưới đây giữ nguyên số liệu lịch sử.

Bộ dữ liệu [Vehicle Detection Dataset](https://www.kaggle.com/datasets/daudshah/vehicle-detection-dataset) có 9.440 ảnh thuộc bảy loại phương tiện. Sau khi bỏ nhãn xe ba bánh (`rickshaw`) và 56 ảnh chỉ có loại xe này, còn 7.517 ảnh huấn luyện, 1.057 ảnh xác thực và 810 ảnh kiểm thử. Tập xác thực dùng để chọn mô hình. Tập kiểm thử dùng để mô tả kết quả sau huấn luyện.

Các hàng dưới đây dùng cùng 810 ảnh kiểm thử, với 2.276 khung bao do người gán nhãn. Cả ba mô hình đều chạy bằng PyTorch.

| Mô hình | mAP50 | mAP50–95 | F1 | Sai số đếm xe theo loại (MAPE) |
|---|---:|---:|---:|---:|
| Ban đầu | 0,5391 | 0,3640 | 0,7162 | 34,19% |
| **Sau lần tinh chỉnh thứ nhất** | **0,5438** | **0,3779** | **0,7282** | **30,59%** |
| Sau lần tinh chỉnh thứ hai | 0,5264 | 0,3750 | 0,7225 | 29,08% |

- **mAP50 và mAP50–95** đo chất lượng phát hiện trung bình trên sáu loại xe. Chỉ số thứ hai xét nhiều mức độ trùng khớp giữa khung bao dự đoán và khung bao chuẩn.
- **F1** kết hợp tỷ lệ dự đoán đúng và tỷ lệ xe được phát hiện. Ngưỡng tin cậy là 0,25. Mỗi dự đoán chỉ ghép với một nhãn cùng loại có tỷ lệ diện tích giao trên hợp (IoU) từ 0,50. mAP và F1 càng cao càng tốt.
- **MAPE** là trung bình của sai số phần trăm tuyệt đối khi đếm từng loại xe trên cả tập ảnh. Giá trị càng thấp càng tốt. Chỉ số này không cho biết số xe khác nhau trong video.

**Vì sao chọn lần tinh chỉnh thứ nhất?** Mô hình này học thêm 100 vòng trên 7.517 ảnh và đạt mAP50–95 cùng F1 cao nhất trong năm phương án so sánh trên tập xác thực ban đầu. Sau khi loại bốn ảnh xác thực trùng với tập huấn luyện, nhóm so sánh lại mô hình đã chọn với phương án học thêm năm vòng. Trên 1.053 ảnh còn lại, hai mô hình cùng đạt mAP50–95 là 0,4184 và F1 là 0,7591 khi làm tròn đến bốn chữ số thập phân. Mô hình đã chọn có sai số đếm thấp hơn: 5,11% so với 5,55%.

Lần tinh chỉnh thứ hai dùng thêm cả 1.057 ảnh xác thực để học trong 50 vòng. Kết quả của lần này chỉ dùng để mô tả trên tập kiểm thử. Các phép đo PyTorch cũ còn chênh lệch giữa hai cách đếm khung bao; xem trang **Đối soát** trong bảng tính.

### Tốc độ xử lý video

Thử nghiệm dùng mô hình lần 1 ở định dạng ONNX FP32 (số thực 32 bit), ngưỡng tin cậy 0,25 và một video gồm 736 khung hình trên CPU Intel Core i7-12700 với bốn luồng xử lý. Mỗi cấu hình chạy ba lần. Bảng trình bày trung vị tốc độ của toàn bộ quy trình, bao gồm cả thời gian lưu video. Kích thước đầu vào ghi theo **chiều cao × chiều rộng**, tính bằng điểm ảnh.

| Vùng ảnh đưa vào xử lý | Đầu vào | Khung hình mỗi giây | Vị trí xe khớp với đánh dấu thủ công |
|---|---:|---:|---:|
| Toàn khung hình | 640 × 640 | 40,50 | 19/27 |
| Hai làn, mở rộng 5% mỗi phía | 640 × 640 | 39,03 | 19/27 |
| **Hai làn, mở rộng 5% mỗi phía** | **384 × 320** | **88,64** | **19/27** |
| Hai làn, mở rộng 10% mỗi phía | 384 × 320 | 93,87 | 18/27 |

Chỉ cắt vùng quan tâm (ROI) và giữ đầu vào 640 × 640 cho kết quả 39,03 khung hình/giây. Khi kết hợp cắt ROI mở rộng 5% mỗi phía với đầu vào 384 × 320, số điểm ảnh đưa vào mô hình giảm 70% và tốc độ nhanh **gấp 2,19 lần** so với xử lý toàn khung hình. Cả hai khớp 19 vị trí nhưng bỏ sót những xe khác nhau. Phương án mở rộng 10% nhanh nhất và khớp ít hơn một vị trí. Với 27 vị trí trên một video, chưa thể kết luận về độ chính xác khi phát hiện xe đi sai làn. Ứng dụng hiện luôn cắt ROI cho mọi nguồn, kể cả tệp video.

### Video trực tiếp và thiết bị nhúng

Trong 123,48 giây thử nghiệm với camera và GPU RTX 3060, ứng dụng xử lý 3.642 trong số 3.770 khung hình đã giải mã, trung bình 29,49 khung hình mỗi giây. Một số đoạn video có thể thiếu hình ảnh. Kết quả này phụ thuộc vào nguồn phát và máy thử nghiệm.

QEMU kiểm tra khả năng chạy chương trình C++ trên kiến trúc ARM 64 bit (ARM64). **Chưa đo tốc độ trực tiếp trên Raspberry Pi 5.**

Đối chiếu [bảy cấu hình ROI và kết quả xác thực](results/fix3/comparison.md), [bảng tính](results/finetuning.xlsx) và [nhật ký CSV](results/finetune-testing.csv). Các đường dẫn trong nhật ký và mã băm phản ánh thời điểm đo. Tệp mẫu hiện nằm ở `samples/`. Dữ liệu tốc độ ROI lịch sử trong CSV dùng quy trình khác với 21 lượt đo FP32 trong bảng tính.

<a id="du-lieu"></a>
## Dữ liệu, huấn luyện và đánh giá

**Thử nghiệm riêng trên camera TP.HCM:** [đợt đầu với bốn lớp](docs/vn4.md) · [tinh chỉnh tiếp từ grid-02](docs/vn4_finetune.md) · [bảng điểm xác thực cập nhật sau từng lượt](results/vn4-ft/report.md). Thí nghiệm này giữ nguyên mô hình sáu lớp của ứng dụng.

Dữ liệu có sẵn nhãn YOLO. Sau khi lọc, nhóm giữ nguyên cách chia tập của nguồn:

| Tập ảnh | Số ảnh | Số khung bao có nhãn | Mục đích |
|---|---:|---:|---|
| Huấn luyện | 7.517 | 21.776 | Học các tham số mô hình |
| Xác thực ban đầu | 1.057 | 3.050 | So sánh các phương án huấn luyện |
| Kiểm thử | 810 | 2.276 | Mô tả kết quả sau huấn luyện |

Tập kiểm thử chỉ có 56 khung bao xe tải và 264 khung bao xe van. Kết quả của các loại xe ít mẫu dễ thay đổi. Bốn ảnh xác thực trùng với ảnh huấn luyện đã được loại trong [phép đánh giá riêng](results/fix3/README.md).

Đặt dữ liệu gốc trong `data/vehicle-detection/`. **Chương trình chuẩn bị dữ liệu xóa và tạo lại thư mục đích.** Chọn thư mục mới, chưa có dữ liệu cần giữ. Ví dụ sau dùng thiết bị đồ họa số 0 và ghi kết quả vào thư mục riêng:

```bash
python scripts/prepare_dataset.py --dst data/thu-nghiem-moi
python scripts/train_yolo11n.py --data data/thu-nghiem-moi/data.yaml \
  --epochs 30 --imgsz 640 --batch 16 --device 0 --project runs/thu-nghiem-moi --name ban-dau
```

Để đánh giá mô hình đã chọn trên tập kiểm thử hoặc xuất mô hình sang định dạng trao đổi ONNX, dùng các lệnh sau. Thay tên tệp kết quả nếu tệp đã tồn tại.

```bash
python scripts/evaluate_yolo.py --weights models/yolo11n_6c_ft.pt \
  --data data/vehicle-detection-6c/data.yaml --split test \
  --op-metrics --count-mape --count-conf 0.25 --output runs/kiem-thu-moi.json
python scripts/export_onnx.py --weights models/yolo11n_6c_ft.pt \
  --output runs/mo-hinh-moi.onnx --imgsz 640
```

Xem [nhật ký thí nghiệm](results/fix3/README.md) để phân biệt tập xác thực ban đầu, tập đã loại ảnh trùng và tập kiểm thử. Các tên `train`, `val` hoặc `valid`, `test` lần lượt chỉ tập huấn luyện, xác thực và kiểm thử trong tệp cấu hình.

<a id="cpp"></a>
## Chương trình C++

Chương trình dòng lệnh dùng OpenCV để xử lý ảnh và ONNX Runtime để chạy mô hình ở định dạng trao đổi ONNX. Trong tên mô hình, `6c` chỉ sáu loại xe, `ft` chỉ lần tinh chỉnh thứ nhất, `640` chỉ đầu vào 640 × 640.

Cần CMake, bộ biên dịch C++17, thư viện phát triển OpenCV và ONNX Runtime. Biến `ONNXRUNTIME_ROOT` trỏ đến thư mục có `include/` và `lib/`, mặc định là `/opt/onnxruntime`. Chạy từ thư mục gốc:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
./cpp/build/laneguard_cpp --source samples/20221003-115037.mp4 \
  --model models/yolo11n_6c_ft_640.onnx \
  --lanes samples/lanes.json --out runs/cpp
```

Mở `runs/cpp/` để xem bảng và video. Chạy `./cpp/build/laneguard_cpp --help` để xem tùy chọn. Tham số `--threads` đặt số luồng cho ONNX Runtime. `--detect-only` chỉ đo bước đọc ảnh và phát hiện xe; kết quả không bao gồm theo dõi, kiểm tra làn hoặc lưu video. `--no-clips` tắt lưu đoạn video. Với nguồn trực tiếp không thể tua lại, chương trình C++ chỉ ghi bảng dữ liệu.

| Thành phần trong `cpp/src/` | Vai trò |
|---|---|
| `config` | Đọc tham số và kiểm tra cấu hình làn |
| `detector` | Đổi kích thước ảnh, thêm phần đệm để giữ tỷ lệ, chạy YOLO và loại khung bao trùng |
| `tracker` | Theo dõi xe bằng ByteTrack, bộ lọc Kalman và thuật toán ghép cặp Hungarian |
| `lanes` | Xác định điểm thuộc làn nào và kiểm tra loại xe được phép |
| `writer` | Ghi bảng chi tiết, bảng tổng hợp và video có đánh dấu xe |
| `main.cpp` | Điều phối các bước xử lý |

<a id="arm64"></a>
## Kiểm tra trên máy ảo ARM64

### Phạm vi mô phỏng

Trình giả lập QEMU 11 chưa mô phỏng đầy đủ chip BCM2712 của Raspberry Pi 5. Cấu hình `-machine virt -cpu cortex-a76` dùng bốn bộ xử lý ảo và 4 GB bộ nhớ. Máy ảo kiểm tra được khả năng chạy phần mềm trên ARM64. Các chân kết nối, giao diện camera, bộ xử lý đồ họa và tốc độ của Raspberry Pi 5 thật vẫn cần được kiểm tra trên thiết bị.

### Tạo và khởi động máy ảo

Cần `qemu-system-aarch64`, `qemu-img`, `xorriso`, `ssh`, `scp` và `curl`. Thư mục mặc định là `/tmp/opencode/vm`; có thể đổi bằng biến `VM_DIR`. Nếu đã có gói chương trình và thư viện ARM64, đặt ở `share/laneguard-arm64-runtime.tgz` trong thư mục máy ảo trước khi tạo máy.

```bash
./scripts/setup_pi5_vm.sh
./scripts/pi5_qemu.sh
```

Lệnh đầu tải Ubuntu 24.04 ARM64, tạo khóa kết nối SSH, khởi động lần đầu, chạy `scripts/vm/trim_guest.sh` và tạo tệp đĩa ảo. Các lần sau chỉ cần lệnh thứ hai. **`FORCE=1` yêu cầu tạo lại máy ảo. Hãy sao lưu dữ liệu trong máy ảo trước khi dùng.**

Bản thử nghiệm khởi động trực tiếp từ nhân Linux, dùng `systemd-networkd` để nhận địa chỉ mạng và không lưu nhật ký hệ thống trên đĩa. Máy ảo đã dùng khoảng 835 MB đĩa, gồm khoảng 267 MB chương trình, thư viện và dữ liệu. Thời gian chờ đến khi kết nối SSH được khoảng 22–25 giây.

Để thử cấu hình khác, chạy một trong các lệnh sau khi đã tắt máy ảo:

```bash
PERF=1 ./scripts/pi5_qemu.sh       # Tám bộ xử lý ảo và 8 GB bộ nhớ
TB_SIZE=2048 ./scripts/pi5_qemu.sh # Đổi dung lượng bộ nhớ đệm mã dịch
PIN_CPUS=0-15 ./scripts/pi5_qemu.sh # Giới hạn các lõi máy chủ mà QEMU được dùng
```

### Biên dịch cho ARM64

Trên Ubuntu ARM64, cài công cụ biên dịch, CMake, `libopencv-dev` và bản ONNX Runtime dành cho `aarch64`. Khi biên dịch cho Cortex-A76, thêm `-DLANEGUARD_PI5=ON` vào lệnh cấu hình CMake. Tùy chọn này bật `-mcpu=cortex-a76 -mtune=cortex-a76`.

Nếu máy chủ dùng x86_64 và đã hỗ trợ chạy phần mềm ARM64 qua QEMU, có thể tạo môi trường biên dịch bằng Docker. Trong ví dụ dưới đây, `arm64-build` là tên môi trường tạm.

```bash
docker run -d --name arm64-build --platform linux/arm64 \
  -v "$PWD:/repo" ubuntu:24.04 sleep infinity
docker exec arm64-build apt-get update
docker exec arm64-build apt-get install -y build-essential cmake libopencv-dev ca-certificates curl
```

Cài ONNX Runtime ARM64 vào `/opt/onnxruntime` bên trong môi trường vừa tạo, sau đó chạy:

```bash
docker exec arm64-build cmake -S /repo/cpp -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DLANEGUARD_PI5=ON
docker exec arm64-build cmake --build /tmp/build -j4
docker exec arm64-build ctest --test-dir /tmp/build --output-on-failure
```

Bản biên dịch thử trên Ubuntu 24.04 cần glibc từ 2.38. Nếu thiết bị dùng Raspberry Pi OS Bookworm với glibc 2.36, hãy biên dịch lại trong môi trường tương ứng. Ubuntu dùng glibc nên thuận tiện cho các thư viện đã biên dịch sẵn.

### Chạy thử và đọc kết quả

Kết nối từ máy chủ bằng `ssh -p 2222 -i /tmp/opencode/vm/id_ed25519 ubuntu@127.0.0.1`. Ví dụ sau giả định đã chép chương trình, thư viện, `models/` và `samples/` vào `/opt/laneguard`. Với gói ARM64 cũ, video nằm ngay trong `/opt/laneguard` và cấu hình làn nằm trong thư mục `results/` của gói. Chạy trong máy ảo:

```bash
cd /opt/laneguard
export LD_LIBRARY_PATH=/opt/laneguard/lib
./laneguard_cpp --model models/yolo11n_6c_ft_640.onnx \
  --source samples/20221003-115037.mp4 --lanes samples/lanes.json \
  --detect-only --max-frames 10 --threads 4
```

Trong phép kiểm tra lịch sử riêng trên cùng 30 khung hình với mô hình dùng số thực dấu phẩy động 32 bit (FP32), bản x86_64 ghi nhận 263 lượt phát hiện và bản ARM64 ghi nhận 262. Cả hai ghi nhận 12 mã theo dõi, hai mã có dấu hiệu sai làn, 40 lượt quan sát cần kiểm tra và hai đoạn video. Kết quả này chỉ dùng để đối chiếu chức năng.

Các tệp `results/qemu_model_benchmarks.json` và `results/pi5_spec_vs_real.json` chứa số liệu lịch sử, cấu hình máy ảo và số liệu tham khảo từ nguồn khác. Không dùng hệ số quy đổi từ máy ảo để công bố tốc độ trên thiết bị thật.

Tắt máy ảo bằng `sudo poweroff` trong máy khách.

<a id="kiem-thu"></a>
## Kiểm thử phần mềm

Sau khi cài các gói Python và biên dịch C++:

```bash
python -m pytest -q
ctest --test-dir cpp/build --output-on-failure
```

Bộ kiểm thử Python kiểm tra quy tắc phân làn, ngưỡng thời gian, xuất video, tải tệp, xử lý nguồn trực tiếp và yêu cầu dừng. Bộ kiểm thử C++ kiểm tra cách đổi kích thước ảnh, loại dự đoán trùng, ghép quỹ đạo, đọc cấu hình và xác định chuỗi sai làn.

<a id="su-co"></a>
## Xử lý sự cố

| Hiện tượng | Cách kiểm tra |
|---|---|
| Không mở được trang | Kiểm tra máy chủ, cổng 8000 và địa chỉ `/healthz`. |
| Không chọn được video mẫu | Kiểm tra `samples/`, `models/yolo11n_6c_ft.pt` và các biến `WEB_`. Nếu dùng Docker, dựng lại ảnh sau khi đổi đường dẫn. |
| Không phát được video | Kiểm tra FFmpeg, thử tệp MP4 mã hóa H.264. |
| Camera ngừng phát | Bấm **Kiểm tra lại** hoặc dùng video mẫu. |
| `exec format error` | Kiểm tra kiến trúc tệp thực thi và khả năng chạy ARM64 trên máy chủ. |
| Không tìm thấy `libonnxruntime.so.1` | Kiểm tra vị trí thư viện và biến `LD_LIBRARY_PATH`. |
| SSH từ chối khóa | Kiểm tra cổng 2222, đường dẫn khóa, tên người dùng `ubuntu` và cấu hình `UsePAM yes`. |
| Máy ảo không nhận địa chỉ mạng | Kiểm tra tên giao diện trong `/etc/systemd/network/10-eth.network`. |
| Không có đoạn video nào | Kiểm tra hướng xe, vùng làn, danh sách xe được phép và ngưỡng thời gian. |
| Máy ảo chạy chậm | Kiểm tra tải máy chủ. Cấu hình `PERF=1` cần đủ bộ nhớ và lõi xử lý. |

<a id="phap-ly"></a>
## Căn cứ pháp lý và giới hạn sử dụng

**Quy tắc hai làn là giả định cho video mẫu.** Khi đổi tuyến đường, cần đối chiếu biển báo, vạch kẻ và điều kiện áp dụng tại chỗ trước khi đặt `allowed_classes`. Phần mềm không xác định được đầy đủ ngoại lệ khi chuyển làn, làn khẩn cấp hoặc quy định theo giờ. Điểm đáy khung bao chỉ xấp xỉ vị trí xe. Số đoạn được đánh dấu không cho biết số vi phạm đã xác minh.

### Văn bản tham khảo

| Văn bản | Hiệu lực | Nội dung đối chiếu |
|---|---|---|
| [Luật 36/2024/QH15](https://vanban.chinhphu.vn/?docid=211194&pageid=27160) | 01/01/2025 | Điều 13: sử dụng và chuyển làn đường |
| [Nghị định 168/2024/NĐ-CP](https://vanban.chinhphu.vn/?docid=212167&pageid=27160) | 01/01/2025 | Xử phạt, trừ điểm giấy phép lái xe (GPLX) |
| [Nghị định 238/2026/NĐ-CP](https://vanban.chinhphu.vn/?docid=218613&pageid=27160) | 15/08/2026 | Sửa đổi, bổ sung Nghị định 168/2024/NĐ-CP |
| Nghị định 336/2025/NĐ-CP | 01/03/2026 | Xử phạt trong hoạt động đường bộ, phân biệt với lỗi điều khiển xe sai làn |

Trên đường có nhiều làn cùng chiều phân biệt bằng vạch kẻ, người lái đi trong một làn và chỉ chuyển làn ở nơi cho phép, mỗi lần sang một làn liền kề, có tín hiệu, quan sát và bảo đảm an toàn. Làn dành riêng cho một loại xe thì loại khác không được đi vào. Quy định về xe thô sơ đi làn bên phải trong cùng không tự động biến mọi làn sát lề thành làn riêng cho xe máy.

### Mức phạt tham khảo

Bảng sau tóm tắt hồ sơ nhóm lập ngày 21/12/2026 theo Nghị định 168 và văn bản sửa đổi. Cần kiểm tra văn bản có hiệu lực tại thời điểm xảy ra sự việc. Các đề xuất sửa đổi trong quá trình nghiên cứu chưa phải căn cứ áp dụng.

| Hành vi | Ô tô | Xe máy |
|---|---|---|
| Đi không đúng phần đường/làn đường quy định | **4–6 triệu đồng**, trừ 2 điểm GPLX | **600–800 nghìn đồng** |
| Đi sai làn **gây tai nạn** | 20–22 triệu đồng, trừ 10 điểm | 10–14 triệu đồng, trừ 10 điểm |
| Không chấp hành biển báo/vạch kẻ đường (lỗi khác) | 400–600 nghìn đồng | 200–400 nghìn đồng |

Xe đạp/xe thô sơ đi sai phần đường: 100–200 nghìn đồng.

- Ô tô: điểm b khoản 5 Điều 6 (mức tiền), khoản 13 Điều 6 (trừ 2 điểm).
- Xe máy: điểm d khoản 3 Điều 7 (600–800 nghìn).
- Gây tai nạn: khoản 10 Điều 6 (ô tô), khoản 10 Điều 7 (xe máy).
- Làn dành riêng (xe buýt, thu phí điện tử, làn ưu tiên…) có mức riêng, có thể cao hơn.

Mức phạt chỉ để tham khảo; cơ quan chức năng quyết định theo hồ sơ thực tế.

**Giới hạn trách nhiệm:** kết quả chỉ hỗ trợ nghiên cứu và rà soát thủ công. Hệ thống không kết luận vi phạm hoặc tự động xử phạt.

<a id="thu-muc"></a>
## Cấu trúc thư mục

| Vị trí | Nội dung |
|---|---|
| [webapp/](webapp/) · [cpp/](cpp/) | Ứng dụng FastAPI và chương trình C++17 |
| [samples/](samples/) | Video mẫu, `lanes.json` và danh sách camera `sample_sources.json` |
| [models/](models/) | Trọng số ban đầu `yolo11n.pt`, các mô hình sáu loại xe và bản xuất ONNX |
| [scripts/](scripts/) · [tests/](tests/) | Chuẩn bị dữ liệu, huấn luyện, đánh giá, tạo tài liệu và máy ảo; kiểm thử Python |
| [results/](results/) | Bảng tính, CSV, kết quả đánh giá, ảnh xác thực cũ trong `val-3/` và hồ sơ `fix3/` |
| [docs/](docs/README.md) | Trang ôn tập, biểu đồ `charts/`, sơ đồ `diagrams/`, mẫu trường `template/`. Bản xuất tài liệu nằm trong `submission/` khi được tạo. |
| [archive/](archive/) | Sổ tay `khoa_luan.ipynb` và bản lưu `pipeline.py.bak`. Sổ tay cũ có xét ngược chiều; chạy từ `archive/`, lưu cấu hình riêng vào `results/lanes-notebook.json`. |
| `data/` · `runs/` · `web_runs/` | Dữ liệu huấn luyện và đầu ra cục bộ, có thể chưa tồn tại trên máy mới |

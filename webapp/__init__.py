"""Giao diện web thử nghiệm phát hiện xe đi sai làn."""

import os as _os
from pathlib import Path as _Path

# FFmpeg đi kèm OpenCV không tự tìm kho chứng chỉ CA của hệ thống, nên mở luồng
# HTTPS (HLS/YouTube) có thể lỗi xác minh chứng chỉ. Phải đặt trước khi bất kỳ
# mô-đun nào nạp OpenCV vì FFmpeg đọc cấu hình TLS ngay lúc khởi tạo.
_CA_FILE = _Path("/etc/ssl/certs/ca-certificates.crt")
if _CA_FILE.is_file():
    _os.environ.setdefault("SSL_CERT_FILE", str(_CA_FILE))
    _os.environ.setdefault("SSL_CERT_DIR", str(_CA_FILE.parent))

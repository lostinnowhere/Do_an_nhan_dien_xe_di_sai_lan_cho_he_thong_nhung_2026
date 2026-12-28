#pragma once

#include <array>
#include <set>
#include <string>
#include <vector>

// Danh sách lớp phương tiện dùng chung cho quy tắc phân loại và kiểm tra lanes.json.
inline const std::set<std::string>& vehicle_classes() {
  static const std::set<std::string> classes = {
      "bicycle", "bus", "car", "motorbike", "truck", "van"};
  return classes;
}

// Một làn đường: tên lane_1 hoặc lane_2 và đa giác các điểm [x, y] theo điểm ảnh của video.
// allowed_classes rỗng = dùng mặc định theo tên làn (lane_1: xe hai bánh,
// lane_2: ô tô). Làn chỉ nằm ở nửa phải đường theo chiều xe đi.
// Có allowed_classes = quy tắc riêng theo biển báo hoặc vạch kẻ thực tế.
struct Lane {
  std::string name;
  std::vector<std::array<float, 2>> points;
  std::vector<std::string> allowed_classes;
};

// Cấu hình chạy từ dòng lệnh.
struct AppConfig {
  std::string model = "models/yolo11n_6c_int8_640.onnx";
  std::string source;                  // tệp video hoặc URL RTSP/RTMP/HTTP
  std::string lanes_path = "samples/lanes.json";
  std::string out_dir = "runs/cpp";
  int imgsz = 640;
  int width = 640;
  double roi_padding = -1;  // < 0: giữ toàn khung
  float conf = 0.25f;
  float iou = 0.5f;
  int max_frames = 1800;
  int min_frames = 10;
  int threads = 0;                     // 0 = ONNX Runtime tự chọn; Raspberry Pi 5 nên đặt 4
  bool write_clips = true;
  bool detect_only = false;
};

// Đọc và kiểm tra lanes.json (định dạng giống sổ tay phân tích và giao diện web).
std::vector<Lane> load_lanes(const std::string& path);
void validate_lanes(const std::vector<Lane>& lanes);

// Nguồn là luồng trực tiếp (RTSP/RTMP/HTTP) hay tệp video.
bool is_stream_source(const std::string& source);

// Phân tích tham số dòng lệnh; ném std::runtime_error nếu sai.
AppConfig parse_args(int argc, char** argv);
std::string usage_text();

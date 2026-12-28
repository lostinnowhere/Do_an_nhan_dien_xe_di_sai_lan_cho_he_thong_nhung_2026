#include "config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif
#include <nlohmann/json.hpp>

namespace {

constexpr int kLaneCount = 2;

bool is_lane_name(const std::string& name) {
  return name == "lane_1" || name == "lane_2";
}

float to_area(const Lane& lane) {
  std::vector<cv::Point2f> pts;
  pts.reserve(lane.points.size());
  for (const auto& p : lane.points) pts.emplace_back(p[0], p[1]);
  return static_cast<float>(std::abs(cv::contourArea(pts)));
}

}  // namespace

std::vector<Lane> load_lanes(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Không tìm thấy tệp cấu hình làn (lanes.json): " + path);
  nlohmann::json raw;
  try {
    in >> raw;
  } catch (const nlohmann::json::exception& exc) {
    throw std::runtime_error("Tệp cấu hình làn (lanes.json) không phải JSON hợp lệ: " + std::string(exc.what()));
  }
  if (!raw.is_array()) throw std::runtime_error("Tệp cấu hình làn (lanes.json) phải là danh sách làn");

  std::vector<Lane> lanes;
  for (const auto& item : raw) {
    if (!item.is_object()) throw std::runtime_error("Mỗi làn phải là một đối tượng JSON");
    Lane lane;
    lane.name = item.value("name", std::string());
    if (!item.contains("points") || !item["points"].is_array()) {
      throw std::runtime_error("Làn " + lane.name + " thiếu trường points (danh sách điểm)");
    }
    for (const auto& point : item["points"]) {
      if (!point.is_array() || point.size() != 2) {
        throw std::runtime_error("Điểm của làn " + lane.name + " phải có dạng [x, y]");
      }
      lane.points.push_back({point[0].get<float>(), point[1].get<float>()});
    }
    if (item.contains("allowed_classes")) {
      const auto& allowed = item["allowed_classes"];
      if (!allowed.is_array() || allowed.empty()) {
        throw std::runtime_error(
            "Danh sách lớp xe được phép (allowed_classes) của làn " + lane.name + " phải là mảng không rỗng");
      }
      for (const auto& entry : allowed) {
        if (!entry.is_string()) {
          throw std::runtime_error(
              "Danh sách lớp xe được phép (allowed_classes) của làn " + lane.name + " phải gồm các chuỗi tên lớp xe");
        }
        const std::string class_name = entry.get<std::string>();
        if (vehicle_classes().count(class_name) == 0) {
          throw std::runtime_error("Lớp xe '" + class_name + "' của làn " + lane.name +
                                   " không hợp lệ");
        }
        if (std::find(lane.allowed_classes.begin(), lane.allowed_classes.end(),
                      class_name) == lane.allowed_classes.end()) {
          lane.allowed_classes.push_back(class_name);
        }
      }
    }
    lanes.push_back(std::move(lane));
  }
  validate_lanes(lanes);
  return lanes;
}

void validate_lanes(const std::vector<Lane>& lanes) {
  if (static_cast<int>(lanes.size()) != kLaneCount) {
    throw std::runtime_error("Tệp cấu hình làn (lanes.json) phải có đúng 2 làn (lane_1, lane_2)");
  }
  std::set<std::string> seen;
  for (const auto& lane : lanes) {
    if (!is_lane_name(lane.name)) {
      throw std::runtime_error("Tên làn không hợp lệ: '" + lane.name + "'. Dùng lane_1, lane_2");
    }
    if (!seen.insert(lane.name).second) {
      throw std::runtime_error("Tên làn bị trùng: " + lane.name);
    }
    if (lane.points.size() < 3) {
      throw std::runtime_error("Làn " + lane.name + " cần ít nhất 3 điểm");
    }
    for (const auto& p : lane.points) {
      if (!std::isfinite(p[0]) || !std::isfinite(p[1])) {
        throw std::runtime_error("Tọa độ làn " + lane.name + " không hợp lệ");
      }
    }
    if (to_area(lane) < 1.0f) {
      throw std::runtime_error("Đa giác của làn " + lane.name + " không có diện tích");
    }
    for (const auto& class_name : lane.allowed_classes) {
      if (vehicle_classes().count(class_name) == 0) {
        throw std::runtime_error("Lớp xe '" + class_name + "' của làn " + lane.name +
                                 " không hợp lệ");
      }
    }
  }
}

bool is_stream_source(const std::string& source) {
  std::string lower = source;
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  for (const char* prefix : {"rtsp://", "rtmp://", "http://", "https://"}) {
    if (lower.rfind(prefix, 0) == 0) return true;
  }
  return false;
}

std::string usage_text() {
  return
      "Dùng: laneguard_cpp --source <video|URL> [tùy chọn]\n"
      "\n"
      "  --source PATH     Tệp video hoặc địa chỉ RTSP, RTMP, HTTP(S) (bắt buộc)\n"
      "  --model PATH      Mô hình YOLO11n ở định dạng ONNX (Open Neural Network Exchange, định dạng trao đổi mô hình); mặc định models/yolo11n_6c_int8_640.onnx\n"
      "  --lanes PATH      Tệp cấu hình làn (lanes.json; lane_1 và lane_2)\n"
      "                    (mặc định samples/lanes.json)\n"
      "  --out DIR         Thư mục kết quả (mặc định runs/cpp)\n"
      "  --imgsz CAO[xRỘNG]  Kích thước ảnh đầu vào: cao hoặc cao x rộng (ví dụ 640, 384x320)\n"
      "  --roi-padding F   Vùng quan tâm (ROI): phần ảnh được cắt để xử lý; đệm mỗi phía theo tỷ lệ (0..0.5)\n"
      "  --conf F          Ngưỡng tin cậy (mặc định 0.25)\n"
      "  --iou F           Ngưỡng giao trên hợp (IoU) dùng để loại hộp trùng (mặc định 0.5)\n"
      "  --max-frames N    Số khung hình tối đa (mặc định 1800)\n"
      "  --min-frames N    Số khung hình liên tiếp tối thiểu (mặc định 10)\n"
      "  --threads N       Số luồng CPU (bộ xử lý trung tâm) cho ONNX Runtime (0 = tự động;\n"
      "                    Raspberry Pi 5 nên dùng 4)\n"
      "  --no-clips        Không tạo đoạn video được đánh dấu\n"
      "  --detect-only     Chỉ phát hiện; không theo dõi, áp dụng quy tắc hoặc tạo đoạn video\n"
      "  --help            Hiện hướng dẫn này\n";
}

AppConfig parse_args(int argc, char** argv) {
  AppConfig cfg;
  auto next_value = [&](int& i, const std::string& flag) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error("Thiếu giá trị cho " + flag);
    return argv[++i];
  };

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      throw std::runtime_error("HELP");
    } else if (arg == "--source") {
      cfg.source = next_value(i, arg);
    } else if (arg == "--model") {
      cfg.model = next_value(i, arg);
    } else if (arg == "--lanes") {
      cfg.lanes_path = next_value(i, arg);
    } else if (arg == "--out") {
      cfg.out_dir = next_value(i, arg);
    } else if (arg == "--imgsz") {
      const auto size = next_value(i, arg);
      const auto sep = size.find('x');
      auto parse_dimension = [](const std::string& text) {
        size_t used;
        const int value = std::stoi(text, &used);
        if (used != text.size()) throw std::runtime_error("Dùng --imgsz CAO hoặc CAOxRỘNG (ví dụ 640 hoặc 384x320)");
        return value;
      };
      cfg.imgsz = parse_dimension(size.substr(0, sep));
      cfg.width = sep == std::string::npos ? cfg.imgsz : parse_dimension(size.substr(sep + 1));
    } else if (arg == "--roi-padding") {
      cfg.roi_padding = std::stod(next_value(i, arg));
      if (!(cfg.roi_padding >= 0 && cfg.roi_padding <= .5))
        throw std::runtime_error("Độ đệm vùng quan tâm (ROI) phải trong [0, 0.5]");
    } else if (arg == "--conf") {
      cfg.conf = std::stof(next_value(i, arg));
    } else if (arg == "--iou") {
      cfg.iou = std::stof(next_value(i, arg));
    } else if (arg == "--max-frames") {
      cfg.max_frames = std::stoi(next_value(i, arg));
    } else if (arg == "--min-frames") {
      cfg.min_frames = std::stoi(next_value(i, arg));
    } else if (arg == "--threads") {
      cfg.threads = std::stoi(next_value(i, arg));
    } else if (arg == "--no-clips") {
      cfg.write_clips = false;
    } else if (arg == "--detect-only") {
      cfg.detect_only = true;
    } else {
      throw std::runtime_error("Tham số không hỗ trợ: " + arg + "\n\n" + usage_text());
    }
  }

  if (cfg.source.empty()) throw std::runtime_error("Thiếu --source\n\n" + usage_text());
  if (cfg.imgsz < 32 || cfg.imgsz % 32 != 0 || cfg.width < 32 || cfg.width % 32 != 0) {
    throw std::runtime_error("--imgsz phải là bội số của 32 và lớn hơn hoặc bằng 32");
  }
  if (cfg.conf <= 0.f || cfg.conf >= 1.f) throw std::runtime_error("--conf phải nằm trong khoảng (0, 1)");
  if (cfg.iou <= 0.f || cfg.iou >= 1.f) throw std::runtime_error("--iou phải nằm trong khoảng (0, 1)");
  if (cfg.max_frames < 1) throw std::runtime_error("--max-frames phải lớn hơn hoặc bằng 1");
  if (cfg.min_frames < 1) throw std::runtime_error("--min-frames phải lớn hơn hoặc bằng 1");
  if (cfg.threads < 0 || cfg.threads > 64) {
    throw std::runtime_error("--threads phải trong khoảng 0..64");
  }
  return cfg;
}

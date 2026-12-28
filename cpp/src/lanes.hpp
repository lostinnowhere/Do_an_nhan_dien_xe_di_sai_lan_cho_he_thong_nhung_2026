#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "config.hpp"

// Loại làn suy ra từ tên: lane_1 = xe máy/xe đạp, lane_2 = ô tô.
enum class LaneKind { Motorbike, Car, Unknown };

// Làn đã chuyển sẵn sang Point2f để không cấp phát lại cho mỗi lượt phát hiện.
struct PreparedLane {
  std::string name;
  std::vector<cv::Point2f> points;
  std::vector<std::string> allowed_classes;
};

bool is_vehicle_class(const std::string& class_name);
LaneKind lane_kind(const std::string& lane_name);
std::vector<PreparedLane> prepare_lanes(const std::vector<Lane>& lanes);
cv::Rect lane_roi(const std::vector<Lane>& lanes, cv::Size size, double padding);

// Xe thuộc lớp không được phép của làn => sai làn.
// allowed_classes rỗng = dùng mặc định theo tên làn.
bool is_wrong_lane(const std::string& class_name, const std::string& lane_name,
                   const std::vector<std::string>& allowed_classes = {});

// Trả về tên làn chứa điểm (x, y) hoặc "unknown".
std::string get_lane_name(float x, float y, const std::vector<PreparedLane>& lanes);

// Một dòng phát hiện đã gán làn, dùng cho quy tắc và xuất CSV/đoạn video.
struct DetRow {
  int frame = 0;
  int track_id = -1;
  std::string class_name;
  float confidence = 0.f;
  float x1 = 0.f, y1 = 0.f, x2 = 0.f, y2 = 0.f;
  std::string lane_name = "unknown";
  std::vector<std::string> lane_allowed_classes;
  bool wrong_lane = false;
  int run_id = -1;
  bool confirmed_violation = false;
};

// Gán run_id + chỉ xác nhận đoạn sai làn đủ dài và liên tiếp.
void confirm_violations(std::vector<DetRow>& rows, int min_frames);

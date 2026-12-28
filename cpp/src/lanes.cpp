#include "lanes.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif

namespace {

const std::set<std::string> kMotorbikeLane = {"motorbike", "bicycle"};
const std::set<std::string> kCarLane = {"car", "bus", "truck", "van"};

}  // namespace

cv::Rect lane_roi(const std::vector<Lane>& lanes, cv::Size size, double padding) {
  validate_lanes(lanes);
  if (!(padding >= 0 && padding <= .5)) throw std::runtime_error("Độ đệm vùng quan tâm (ROI) không hợp lệ");
  int x0 = size.width, y0 = size.height, x1 = 0, y1 = 0;
  for (const auto& lane : lanes) {
    for (const auto& p : lane.points) {
      if (p[0] < 0 || p[1] < 0 || p[0] >= size.width || p[1] >= size.height)
        throw std::runtime_error("Cần hiệu chỉnh làn theo kích thước video");
      x0 = std::min(x0, static_cast<int>(std::floor(p[0])));
      y0 = std::min(y0, static_cast<int>(std::floor(p[1])));
      x1 = std::max(x1, static_cast<int>(std::ceil(p[0])) + 1);
      y1 = std::max(y1, static_cast<int>(std::ceil(p[1])) + 1);
    }
  }
  const int dx = std::ceil(padding * size.width), dy = std::ceil(padding * size.height);
  return cv::Rect(x0 - dx, y0 - dy, x1 - x0 + 2 * dx, y1 - y0 + 2 * dy)
         & cv::Rect(cv::Point(), size);
}

bool is_vehicle_class(const std::string& class_name) {
  return vehicle_classes().count(class_name) > 0;
}

LaneKind lane_kind(const std::string& lane_name) {
  if (lane_name == "lane_1") return LaneKind::Motorbike;
  if (lane_name == "lane_2") return LaneKind::Car;
  return LaneKind::Unknown;
}

std::vector<PreparedLane> prepare_lanes(const std::vector<Lane>& lanes) {
  std::vector<PreparedLane> prepared;
  prepared.reserve(lanes.size());
  for (const auto& lane : lanes) {
    PreparedLane item;
    item.name = lane.name;
    item.allowed_classes = lane.allowed_classes;
    item.points.reserve(lane.points.size());
    for (const auto& point : lane.points) {
      item.points.emplace_back(point[0], point[1]);
    }
    prepared.push_back(std::move(item));
  }
  return prepared;
}

bool is_wrong_lane(const std::string& class_name, const std::string& lane_name,
                   const std::vector<std::string>& allowed_classes) {
  if (lane_name == "unknown" || !is_vehicle_class(class_name)) return false;
  if (!allowed_classes.empty()) {
    return std::find(allowed_classes.begin(), allowed_classes.end(), class_name) ==
           allowed_classes.end();
  }
  const LaneKind kind = lane_kind(lane_name);
  if (kind == LaneKind::Unknown) return false;
  const auto& allowed = kind == LaneKind::Motorbike ? kMotorbikeLane : kCarLane;
  return allowed.count(class_name) == 0;
}

std::string get_lane_name(float x, float y, const std::vector<PreparedLane>& lanes) {
  for (const auto& lane : lanes) {
    if (cv::pointPolygonTest(lane.points, cv::Point2f(x, y), false) >= 0) {
      return lane.name;
    }
  }
  return "unknown";
}

void confirm_violations(std::vector<DetRow>& rows, int min_frames) {
  // Sắp theo mã theo dõi rồi thời gian để tính run_id.
  std::stable_sort(rows.begin(), rows.end(), [](const DetRow& a, const DetRow& b) {
    if (a.track_id != b.track_id) return a.track_id < b.track_id;
    return a.frame < b.frame;
  });

  // Chỉ tính vi phạm khi xe di chuyển từ dưới lên (theo quy ước giao thông
  // Việt Nam); trường hợp đi từ trên xuống (ngược chiều) không tính.
  const float min_delta_y = 20.0f;
  std::map<int, bool> seen_track;
  std::map<int, std::pair<float, float>> y_span;
  for (const auto& row : rows) {
    if (!seen_track[row.track_id]) {
      seen_track[row.track_id] = true;
      y_span[row.track_id] = {row.y2, row.y2};
    } else {
      y_span[row.track_id].second = row.y2;
    }
  }
  std::set<int> up_tracks;
  for (const auto& entry : y_span) {
    if (entry.second.second - entry.second.first < -min_delta_y) {
      up_tracks.insert(entry.first);
    }
  }

  struct RunInfo {
    int count = 0;
    std::vector<size_t> indices;
  };
  std::map<std::pair<int, int>, RunInfo> runs;
  std::map<int, int> current_run;               // mã theo dõi -> run_id hiện tại
  std::map<int, std::pair<int, std::string>> prev;  // mã theo dõi -> (khung hình, lớp)
  std::map<int, bool> prev_wrong;
  int run_seq = 0;

  for (size_t i = 0; i < rows.size(); ++i) {
    DetRow& row = rows[i];
    row.wrong_lane = is_wrong_lane(row.class_name, row.lane_name,
                                   row.lane_allowed_classes) &&
                      up_tracks.count(row.track_id) > 0;

    bool same = false;
    const auto it = prev.find(row.track_id);
    if (it != prev.end()) {
      same = prev_wrong[row.track_id] == row.wrong_lane &&
             it->second.second == row.class_name &&
             row.frame == it->second.first + 1;
    }

    int run_id = 0;
    if (same) {
      run_id = current_run[row.track_id];
    } else {
      run_id = ++run_seq;
      current_run[row.track_id] = run_id;
    }
    row.run_id = run_id;

    auto& info = runs[{row.track_id, run_id}];
    info.count += 1;
    info.indices.push_back(i);

    prev[row.track_id] = {row.frame, row.class_name};
    prev_wrong[row.track_id] = row.wrong_lane;
  }

  for (const auto& [key, info] : runs) {
    if (info.count < min_frames) continue;
    for (size_t idx : info.indices) {
      if (rows[idx].wrong_lane) rows[idx].confirmed_violation = true;
    }
  }
}

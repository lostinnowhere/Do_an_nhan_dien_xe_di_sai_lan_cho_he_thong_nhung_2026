#pragma once

#include <array>
#include <string>
#include <vector>

#include "detector.hpp"

// Kết quả tracking của một frame.
struct TrackRow {
  int track_id = -1;
  int class_id = -1;
  std::string class_name;
  float score = 0.f;
  cv::Rect2f box;
};

// Gán cực tiểu cho ma trận chi phí (Hungarian). Trả về cột cho mỗi hàng, -1 nếu không gán.
std::vector<int> hungarian(const std::vector<std::vector<float>>& cost);

enum class TrackState { New, Tracked, Lost, Removed };

// Trạng thái Kalman 8 chiều: [cx, cy, a, h, vcx, vcy, va, vh].
struct KalmanState {
  std::array<float, 8> mean{};
  std::array<float, 64> cov{};
};

struct ByteTrackItem {
  int track_id = 0;
  int class_id = -1;
  std::string class_name;
  float score = 0.f;
  int frame_id = 0;
  int start_frame = 0;
  bool is_activated = false;
  TrackState state = TrackState::New;
  cv::Rect2f tlbr;
  KalmanState kf;
};

// ByteTrack rút gọn: Kalman + ghép 2 tầng (high/low score).
class ByteTracker {
 public:
  explicit ByteTracker(int max_lost = 30, float high_thresh = 0.25f,
                       float low_thresh = 0.1f, float match_thresh = 0.8f);

  std::vector<TrackRow> update(const std::vector<Detection>& detections, int frame_id);

 private:
  std::vector<ByteTrackItem> tracks_;
  int next_id_ = 0;
  int max_lost_;
  float high_thresh_;
  float low_thresh_;
  float match_thresh_;
};

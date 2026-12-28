#include "tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace {

// ---------- Ma trận nhỏ kiểu template ----------

template <int R, int C>
struct Mat {
  std::array<float, R * C> data{};
  float& operator()(int r, int c) { return data[r * C + c]; }
  float operator()(int r, int c) const { return data[r * C + c]; }
};

template <int R, int K, int C>
Mat<R, C> mat_mul(const Mat<R, K>& a, const Mat<K, C>& b) {
  Mat<R, C> out;
  for (int r = 0; r < R; ++r) {
    for (int k = 0; k < K; ++k) {
      const float v = a(r, k);
      if (v == 0.f) continue;
      for (int c = 0; c < C; ++c) out(r, c) += v * b(k, c);
    }
  }
  return out;
}

template <int R, int C>
Mat<C, R> mat_transpose(const Mat<R, C>& a) {
  Mat<C, R> out;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) out(c, r) = a(r, c);
  return out;
}

template <int R, int C>
Mat<R, C> mat_add(const Mat<R, C>& a, const Mat<R, C>& b) {
  Mat<R, C> out;
  for (int i = 0; i < R * C; ++i) out.data[i] = a.data[i] + b.data[i];
  return out;
}

template <int R, int C>
Mat<R, C> mat_sub(const Mat<R, C>& a, const Mat<R, C>& b) {
  Mat<R, C> out;
  for (int i = 0; i < R * C; ++i) out.data[i] = a.data[i] - b.data[i];
  return out;
}

template <int N>
Mat<N, N> mat_identity() {
  Mat<N, N> out;
  for (int i = 0; i < N; ++i) out(i, i) = 1.f;
  return out;
}

// Nghịch đảo bằng Gauss-Jordan (double để ổn định).
template <int N>
Mat<N, N> mat_inverse(const Mat<N, N>& in) {
  constexpr int W = 2 * N;
  std::array<double, N * W> a{};
  for (int r = 0; r < N; ++r) {
    for (int c = 0; c < N; ++c) a[r * W + c] = in(r, c);
    a[r * W + N + r] = 1.0;
  }
  for (int col = 0; col < N; ++col) {
    int pivot = col;
    for (int r = col + 1; r < N; ++r) {
      if (std::abs(a[r * W + col]) > std::abs(a[pivot * W + col])) pivot = r;
    }
    if (std::abs(a[pivot * W + col]) < 1e-12) return Mat<N, N>{};
    if (pivot != col) {
      for (int c = 0; c < W; ++c) std::swap(a[col * W + c], a[pivot * W + c]);
    }
    const double d = a[col * W + col];
    for (int c = 0; c < W; ++c) a[col * W + c] /= d;
    for (int r = 0; r < N; ++r) {
      if (r == col) continue;
      const double f = a[r * W + col];
      if (f == 0.0) continue;
      for (int c = 0; c < W; ++c) a[r * W + c] -= f * a[col * W + c];
    }
  }
  Mat<N, N> out;
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c) out(r, c) = static_cast<float>(a[r * W + N + c]);
  return out;
}

// ---------- Kalman ----------

using Mat8 = Mat<8, 8>;
using Mat4 = Mat<4, 4>;
using Mat48 = Mat<4, 8>;
using Mat84 = Mat<8, 4>;
using Vec8 = Mat<8, 1>;
using Vec4 = Mat<4, 1>;

constexpr float kStdPos = 1.f / 20.f;
constexpr float kStdVel = 1.f / 160.f;

Mat8 motion_matrix() {
  Mat8 f = mat_identity<8>();
  for (int i = 0; i < 4; ++i) f(i, i + 4) = 1.f;
  return f;
}

Mat8 diag_cov(const Vec8& std) {
  Mat8 cov;
  for (int i = 0; i < 8; ++i) cov(i, i) = std(i, 0) * std(i, 0);
  return cov;
}

Mat48 measurement_matrix() {
  Mat48 h;
  for (int i = 0; i < 4; ++i) h(i, i) = 1.f;
  return h;
}

void kf_initiate(KalmanState& kf, const Vec4& z) {
  const float h = z(3, 0);
  for (int i = 0; i < 4; ++i) kf.mean[i] = z(i, 0);
  Vec8 std;
  std(0, 0) = 2 * kStdPos * h;
  std(1, 0) = 2 * kStdPos * h;
  std(2, 0) = 1e-2f;
  std(3, 0) = 2 * kStdPos * h;
  std(4, 0) = 10 * kStdVel * h;
  std(5, 0) = 10 * kStdVel * h;
  std(6, 0) = 1e-5f;
  std(7, 0) = 10 * kStdVel * h;
  const Mat8 cov = diag_cov(std);
  for (int i = 0; i < 64; ++i) kf.cov[i] = cov.data[i];
}

void kf_predict(KalmanState& kf) {
  const float h = kf.mean[3];
  Vec8 std;
  std(0, 0) = kStdPos * h;
  std(1, 0) = kStdPos * h;
  std(2, 0) = 1e-2f;
  std(3, 0) = kStdPos * h;
  std(4, 0) = kStdVel * h;
  std(5, 0) = kStdVel * h;
  std(6, 0) = 1e-5f;
  std(7, 0) = kStdVel * h;

  const Mat8 f = motion_matrix();
  Vec8 mean;
  for (int i = 0; i < 8; ++i) mean(i, 0) = kf.mean[i];
  Mat8 cov;
  for (int i = 0; i < 64; ++i) cov.data[i] = kf.cov[i];

  mean = mat_mul(f, mean);
  cov = mat_add(mat_mul(mat_mul(f, cov), mat_transpose(f)), diag_cov(std));
  for (int i = 0; i < 8; ++i) kf.mean[i] = mean(i, 0);
  for (int i = 0; i < 64; ++i) kf.cov[i] = cov.data[i];
}

void kf_update(KalmanState& kf, const Vec4& z) {
  const float h_box = kf.mean[3];
  Vec4 std;
  std(0, 0) = kStdPos * h_box;
  std(1, 0) = kStdPos * h_box;
  std(2, 0) = 1e-1f;
  std(3, 0) = kStdPos * h_box;

  const Mat48 h = measurement_matrix();
  Vec8 mean;
  for (int i = 0; i < 8; ++i) mean(i, 0) = kf.mean[i];
  Mat8 cov;
  for (int i = 0; i < 64; ++i) cov.data[i] = kf.cov[i];

  Vec4 proj = mat_mul(h, mean);
  Mat4 s = mat_mul(mat_mul(h, cov), mat_transpose(h));
  for (int i = 0; i < 4; ++i) s(i, i) += std(i, 0) * std(i, 0);

  const Mat84 k = mat_mul(mat_mul(cov, mat_transpose(h)), mat_inverse(s));
  Vec4 innovation = z;
  for (int i = 0; i < 4; ++i) innovation.data[i] -= proj.data[i];
  mean = mat_add(mean, mat_mul(k, innovation));
  cov = mat_mul(mat_sub(mat_identity<8>(), mat_mul(k, h)), cov);

  for (int i = 0; i < 8; ++i) kf.mean[i] = mean(i, 0);
  for (int i = 0; i < 64; ++i) kf.cov[i] = cov.data[i];
}

Vec4 tlbr_to_xyah(const cv::Rect2f& box) {
  Vec4 z;
  const float w = box.width;
  const float h = box.height;
  z(0, 0) = box.x + w / 2.f;
  z(1, 0) = box.y + h / 2.f;
  z(2, 0) = h > 0.f ? w / h : 1.f;
  z(3, 0) = h;
  return z;
}

cv::Rect2f xyah_to_tlbr(const Vec8& mean) {
  const float cx = mean(0, 0);
  const float cy = mean(1, 0);
  const float a = mean(2, 0);
  const float h = mean(3, 0);
  const float w = a * h;
  return cv::Rect2f(cx - w / 2.f, cy - h / 2.f, w, h);
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float x1 = std::max(a.x, b.x);
  const float y1 = std::max(a.y, b.y);
  const float x2 = std::min(a.x + a.width, b.x + b.width);
  const float y2 = std::min(a.y + a.height, b.y + b.height);
  const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
  const float uni = a.area() + b.area() - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

std::vector<std::pair<int, int>> match_cost(const std::vector<std::vector<float>>& cost,
                                            float threshold) {
  std::vector<std::pair<int, int>> matches;
  if (cost.empty() || cost[0].empty()) return matches;
  const std::vector<int> assign = hungarian(cost);
  for (int r = 0; r < static_cast<int>(assign.size()); ++r) {
    const int c = assign[r];
    if (c >= 0 && c < static_cast<int>(cost[r].size()) && cost[r][c] <= threshold) {
      matches.emplace_back(r, c);
    }
  }
  return matches;
}

void track_from_detection(ByteTrackItem& track, const Detection& det, int frame_id) {
  track.class_id = det.class_id;
  track.class_name = det.class_name;
  track.score = det.score;
  track.tlbr = det.box;
  track.frame_id = frame_id;
  kf_initiate(track.kf, tlbr_to_xyah(det.box));
}

void update_track(ByteTrackItem& track, const Detection& det, int frame_id) {
  track.class_id = det.class_id;
  track.class_name = det.class_name;
  track.score = det.score;
  track.frame_id = frame_id;
  track.state = TrackState::Tracked;
  track.is_activated = true;
  kf_update(track.kf, tlbr_to_xyah(det.box));
  Vec8 mean;
  for (int i = 0; i < 8; ++i) mean(i, 0) = track.kf.mean[i];
  track.tlbr = xyah_to_tlbr(mean);
}

}  // namespace

// Hungarian cổ điển (thuật toán thế năng, O(n^3)).
std::vector<int> hungarian(const std::vector<std::vector<float>>& cost) {
  const int rows = static_cast<int>(cost.size());
  if (rows == 0) return {};
  const int cols = static_cast<int>(cost[0].size());
  if (cols == 0) return std::vector<int>(rows, -1);

  const int size = std::max(rows, cols);
  const double big = 1e6;
  std::vector<std::vector<double>> a(size + 1, std::vector<double>(size + 1, big));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) a[r + 1][c + 1] = cost[r][c];
  }

  std::vector<double> u(size + 1), v(size + 1);
  std::vector<int> p(size + 1), way(size + 1);
  for (int i = 1; i <= size; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(size + 1, std::numeric_limits<double>::infinity());
    std::vector<char> used(size + 1, 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      int j1 = 0;
      double delta = std::numeric_limits<double>::infinity();
      for (int j = 1; j <= size; ++j) {
        if (used[j]) continue;
        const double cur = a[i0][j] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= size; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<int> result(rows, -1);
  for (int j = 1; j <= size; ++j) {
    const int i = p[j];
    if (i >= 1 && i <= rows && j <= cols) result[i - 1] = j - 1;
  }
  return result;
}

ByteTracker::ByteTracker(int max_lost, float high_thresh, float low_thresh,
                         float match_thresh)
    : max_lost_(max_lost),
      high_thresh_(high_thresh),
      low_thresh_(low_thresh),
      match_thresh_(match_thresh) {}

std::vector<TrackRow> ByteTracker::update(const std::vector<Detection>& detections,
                                          int frame_id) {
  // 1) Tách kết quả phát hiện theo điểm tin cậy.
  std::vector<Detection> high;
  std::vector<Detection> low;
  for (const auto& det : detections) {
    if (det.score >= high_thresh_) {
      high.push_back(det);
    } else if (det.score >= low_thresh_) {
      low.push_back(det);
    }
  }

  // 2) Dự đoán Kalman cho mã theo dõi đang hoạt động hoặc bị mất dấu.
  for (auto& track : tracks_) {
    if (track.state == TrackState::Tracked || track.state == TrackState::Lost) {
      kf_predict(track.kf);
      Vec8 mean;
      for (int i = 0; i < 8; ++i) mean(i, 0) = track.kf.mean[i];
      track.tlbr = xyah_to_tlbr(mean);
    }
  }

  // 3) Ghép tầng 1: mã đang theo dõi hoặc bị mất dấu với kết quả phát hiện mức cao.
  std::vector<int> pool;
  for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
    if (tracks_[i].state == TrackState::Tracked || tracks_[i].state == TrackState::Lost) {
      pool.push_back(i);
    }
  }
  std::vector<std::vector<float>> cost1(pool.size(), std::vector<float>(high.size()));
  for (size_t r = 0; r < pool.size(); ++r) {
    for (size_t c = 0; c < high.size(); ++c) {
      cost1[r][c] = 1.f - iou(tracks_[pool[r]].tlbr, high[c].box) * high[c].score;
    }
  }
  const auto matches1 = match_cost(cost1, match_thresh_);
  std::vector<char> high_used(high.size(), 0);
  std::vector<char> pool_used(pool.size(), 0);
  for (const auto& [r, c] : matches1) {
    update_track(tracks_[pool[r]], high[c], frame_id);
    pool_used[r] = 1;
    high_used[c] = 1;
  }

  // 4) Ghép tầng 2: mã còn lại với kết quả phát hiện mức thấp (chỉ theo IoU).
  std::vector<int> pool2;
  for (size_t r = 0; r < pool.size(); ++r) {
    if (!pool_used[r]) pool2.push_back(pool[r]);
  }
  std::vector<std::vector<float>> cost2(pool2.size(), std::vector<float>(low.size()));
  for (size_t r = 0; r < pool2.size(); ++r) {
    for (size_t c = 0; c < low.size(); ++c) {
      cost2[r][c] = 1.f - iou(tracks_[pool2[r]].tlbr, low[c].box);
    }
  }
  const auto matches2 = match_cost(cost2, 0.5f);
  std::vector<char> low_used(low.size(), 0);
  std::vector<char> pool2_used(pool2.size(), 0);
  for (const auto& [r, c] : matches2) {
    update_track(tracks_[pool2[r]], low[c], frame_id);
    pool2_used[r] = 1;
    low_used[c] = 1;
  }
  for (size_t r = 0; r < pool2.size(); ++r) {
    if (pool2_used[r]) continue;
    ByteTrackItem& track = tracks_[pool2[r]];
    if (track.state == TrackState::Tracked) track.state = TrackState::Lost;
  }

  // 5) Ghép tầng 3: mã chưa xác nhận với kết quả phát hiện mức cao còn lại.
  std::vector<int> unconfirmed;
  for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
    if (tracks_[i].state == TrackState::New) unconfirmed.push_back(i);
  }
  std::vector<int> high_left;
  for (size_t c = 0; c < high.size(); ++c) {
    if (!high_used[c]) high_left.push_back(static_cast<int>(c));
  }
  std::vector<std::vector<float>> cost3(unconfirmed.size(), std::vector<float>(high_left.size()));
  for (size_t r = 0; r < unconfirmed.size(); ++r) {
    for (size_t c = 0; c < high_left.size(); ++c) {
      cost3[r][c] = 1.f - iou(tracks_[unconfirmed[r]].tlbr, high[high_left[c]].box);
    }
  }
  const auto matches3 = match_cost(cost3, 0.7f);
  std::vector<char> unconfirmed_used(unconfirmed.size(), 0);
  for (const auto& [r, c] : matches3) {
    update_track(tracks_[unconfirmed[r]], high[high_left[c]], frame_id);
    unconfirmed_used[r] = 1;
    high_used[high_left[c]] = 1;
  }
  for (size_t r = 0; r < unconfirmed.size(); ++r) {
    if (!unconfirmed_used[r]) tracks_[unconfirmed[r]].state = TrackState::Removed;
  }

  // 6) Tạo mã theo dõi mới cho kết quả phát hiện mức cao chưa ghép.
  // Mã mới chưa được báo cáo: phải khớp ở khung hình kế tiếp mới kích hoạt (giống ByteTrack).
  for (size_t c = 0; c < high.size(); ++c) {
    if (high_used[c]) continue;
    ByteTrackItem track;
    track.track_id = ++next_id_;
    track.start_frame = frame_id;
    track.state = TrackState::New;
    track.is_activated = false;
    track_from_detection(track, high[c], frame_id);
    tracks_.push_back(std::move(track));
  }

  // 6b) Loại mã theo dõi trùng: cùng lớp, chồng lấn nhiều -> giữ mã bắt đầu sớm hơn.
  for (size_t i = 0; i < tracks_.size(); ++i) {
    if (tracks_[i].state != TrackState::Tracked || !tracks_[i].is_activated) continue;
    for (size_t j = i + 1; j < tracks_.size(); ++j) {
      if (tracks_[j].state != TrackState::Tracked || !tracks_[j].is_activated) continue;
      if (tracks_[i].class_id != tracks_[j].class_id) continue;
      if (iou(tracks_[i].tlbr, tracks_[j].tlbr) <= 0.15f) continue;
      ByteTrackItem& drop =
          tracks_[i].start_frame <= tracks_[j].start_frame ? tracks_[j] : tracks_[i];
      drop.state = TrackState::Removed;
    }
  }

  // 7) Xóa mã theo dõi đã mất quá lâu hoặc bị loại.
  tracks_.erase(
      std::remove_if(tracks_.begin(), tracks_.end(),
                     [&](const ByteTrackItem& track) {
                       if (track.state == TrackState::Removed) return true;
                       return track.state == TrackState::Lost &&
                              frame_id - track.frame_id > max_lost_;
                     }),
      tracks_.end());

  // 8) Trả về các mã theo dõi đang hoạt động.
  std::vector<TrackRow> rows;
  for (const auto& track : tracks_) {
    if (track.state != TrackState::Tracked || !track.is_activated) continue;
    TrackRow row;
    row.track_id = track.track_id;
    row.class_id = track.class_id;
    row.class_name = track.class_name;
    row.score = track.score;
    row.box = track.tlbr;
    rows.push_back(std::move(row));
  }
  return rows;
}

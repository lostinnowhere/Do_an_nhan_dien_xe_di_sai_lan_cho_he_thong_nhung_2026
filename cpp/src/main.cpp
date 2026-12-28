#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "config.hpp"
#include "detector.hpp"
#include "lanes.hpp"
#include "tracker.hpp"
#include "writer.hpp"

namespace fs = std::filesystem;

namespace {

std::string vehicle_label(const std::string& name) {
  if (name == "bicycle") return "Xe đạp";
  if (name == "bus") return "Xe buýt";
  if (name == "car") return "Ô tô";
  if (name == "motorbike") return "Xe máy";
  if (name == "truck") return "Xe tải";
  if (name == "van") return "Xe van";
  return name;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const AppConfig cfg = parse_args(argc, argv);
    const std::vector<Lane> lanes = load_lanes(cfg.lanes_path);
    const std::vector<PreparedLane> prepared_lanes = prepare_lanes(lanes);

    cv::VideoCapture cap(cfg.source);
    if (!cap.isOpened()) {
      throw std::runtime_error("Không mở được nguồn video: " + cfg.source);
    }

    if (cfg.threads > 0) cv::setNumThreads(cfg.threads);
    Detector detector(cfg.model, cfg.imgsz, cfg.conf, cfg.iou, cfg.threads, cfg.width);
    ByteTracker tracker;

    std::vector<DetRow> rows;
    std::map<std::string, int> detect_counts;
    int frame_id = 0;
    cv::Mat frame;
    cv::Rect roi;
    cv::Size original;
    const auto detect_started = std::chrono::steady_clock::now();
    while (frame_id < cfg.max_frames && cap.read(frame)) {
      ++frame_id;
      if (frame_id == 1) {
        original = frame.size();
        roi = cfg.roi_padding < 0 ? cv::Rect(cv::Point(), original)
                                  : lane_roi(lanes, original, cfg.roi_padding);
        std::cout << "Vùng quan tâm (ROI): " << roi << " · kích thước tensor (cao × rộng): " << cfg.imgsz << " × " << cfg.width << "\n";
      }
      if (original != frame.size()) throw std::runtime_error("Kích thước video thay đổi");
      auto detections = detector.infer(frame(roi));
      for (auto& det : detections) {
        det.box &= cv::Rect2f(0, 0, roi.width, roi.height);
        det.box += cv::Point2f(roi.x, roi.y);
      }
      detections.erase(std::remove_if(detections.begin(), detections.end(),
                       [](const Detection& d) { return d.box.empty(); }), detections.end());
      if (cfg.detect_only) {
        for (const auto& det : detections) {
          if (is_vehicle_class(det.class_name)) detect_counts[det.class_name] += 1;
        }
        if (frame_id % 10 == 0) {
          std::cout << "Khung hình " << frame_id << "/" << cfg.max_frames << "\n";
        }
        continue;
      }
      const std::vector<TrackRow> tracks = tracker.update(detections, frame_id);

      for (const auto& track : tracks) {
        if (!is_vehicle_class(track.class_name)) continue;
        DetRow row;
        row.frame = frame_id;
        row.track_id = track.track_id;
        row.class_name = track.class_name;
        row.confidence = track.score;
        row.x1 = track.box.x;
        row.y1 = track.box.y;
        row.x2 = track.box.x + track.box.width;
        row.y2 = track.box.y + track.box.height;
        row.lane_name = get_lane_name((row.x1 + row.x2) / 2.f, row.y2, prepared_lanes);
        for (const auto& lane : prepared_lanes) {
          if (lane.name == row.lane_name) {
            row.lane_allowed_classes = lane.allowed_classes;
            break;
          }
        }
        rows.push_back(std::move(row));
      }

      if (frame_id % 10 == 0) {
        std::cout << "Khung hình " << frame_id << "/" << cfg.max_frames << " · "
                  << rows.size() << " lượt phát hiện\n";
      }
    }
    cap.release();

    if (cfg.detect_only) {
      int total = 0;
      std::string distribution;
      for (const auto& [name, count] : detect_counts) {
        total += count;
         distribution += vehicle_label(name) + "=" + std::to_string(count) + " ";
      }
      const double seconds = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - detect_started).count();
      const double fps = seconds > 0 ? frame_id / seconds : 0.0;
      std::cout << "Chỉ phát hiện: " << frame_id << " khung hình · " << total
                << " lượt phát hiện · " << distribution << "\n";
      std::cout << "Thời gian: " << seconds << " giây · " << fps << " khung hình/giây\n";
      return 0;
    }

    if (!frame_id) throw std::runtime_error("Không đọc được khung hình");

    confirm_violations(rows, cfg.min_frames);
    std::vector<DetRow> detail;
    for (const auto& row : rows) {
      if (row.confirmed_violation) detail.push_back(row);
    }

    fs::create_directories(cfg.out_dir);
    write_detail_csv((fs::path(cfg.out_dir) / "traffic_violations_detail.csv").string(), detail);
    write_summary_csv((fs::path(cfg.out_dir) / "traffic_violations_summary.csv").string(), detail);

    int clips = 0;
    if (cfg.write_clips) clips = export_clips(cfg, lanes, detail);

    std::set<int> tracks;
    std::set<int> violation_tracks;
    for (const auto& row : rows) tracks.insert(row.track_id);
    for (const auto& row : detail) violation_tracks.insert(row.track_id);

    std::cout << "Hoàn tất: " << frame_id << " khung hình · " << rows.size() << " lượt phát hiện · "
              << tracks.size() << " mã theo dõi · " << violation_tracks.size()
              << " mã theo dõi được đánh dấu · " << detail.size() << " khung hình được đánh dấu · "
              << clips << " đoạn video\n";
    std::cout << "Kết quả: " << cfg.out_dir << "\n";
    return 0;
  } catch (const std::exception& exc) {
    const std::string message = exc.what();
    if (message == "HELP") {
      std::cout << usage_text();
      return 0;
    }
    std::cerr << "Lỗi: " << message << "\n";
    return 1;
  }
}

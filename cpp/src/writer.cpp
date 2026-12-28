#include "writer.hpp"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <tuple>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace fs = std::filesystem;

namespace {

std::string join_set(const std::set<std::string>& values) {
  std::string out;
  for (const auto& value : values) {
    if (!out.empty()) out += ",";
    out += value;
  }
  return out;
}

std::string vehicle_label(const std::string& class_name) {
  if (class_name == "car") return "Ô tô";
  if (class_name == "bus") return "Xe buýt";
  if (class_name == "truck") return "Xe tải";
  if (class_name == "van") return "Xe van";
  if (class_name == "motorbike") return "Xe máy";
  if (class_name == "bicycle") return "Xe đạp";
  return class_name;
}

void annotate(cv::Mat& frame, const std::vector<Lane>& lanes, const DetRow& row,
              int event) {
  cv::Mat overlay = frame.clone();
  for (const auto& lane : lanes) {
    std::vector<cv::Point> pts;
    for (const auto& p : lane.points) pts.emplace_back(cv::Point(int(p[0]), int(p[1])));
    if (pts.size() < 3) continue;
    std::vector<std::vector<cv::Point>> polys{pts};
    cv::fillPoly(overlay, polys, cv::Scalar(90, 120, 16));
    cv::polylines(frame, polys, true, cv::Scalar(120, 180, 30), 2);
    const std::string lane_label =
        lane.name == "lane_1" ? "Làn 1" : lane.name == "lane_2" ? "Làn 2" : lane.name;
    cv::putText(frame, lane_label, pts[0] + cv::Point(4, 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(120, 180, 30), 1, cv::LINE_AA);
  }
  cv::addWeighted(overlay, 0.12, frame, 0.88, 0, frame);

  const cv::Rect box(int(row.x1), int(row.y1), int(row.x2 - row.x1), int(row.y2 - row.y1));
  cv::rectangle(frame, box, cv::Scalar(0, 0, 255), 2);
  const std::string label = "Mã theo dõi " + std::to_string(row.track_id) + " | " +
                           vehicle_label(row.class_name) + " | được đánh dấu | lượt " +
                           std::to_string(event);
  cv::putText(frame, label, cv::Point(box.x, std::max(18, box.y - 6)),
              cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
}

}  // namespace

void write_detail_csv(const std::string& path, const std::vector<DetRow>& rows) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Không ghi được " + path);
  out << "frame,track_id,class_name,confidence,x1,y1,x2,y2,bottom_x,bottom_y,"
         "lane_name,wrong_lane,violation_type,run_id,confirmed_violation\n";
  for (const auto& r : rows) {
    out << r.frame << ',' << r.track_id << ',' << r.class_name << ',' << r.confidence
        << ',' << r.x1 << ',' << r.y1 << ',' << r.x2 << ',' << r.y2
        << ',' << (r.x1 + r.x2) / 2.f << ',' << r.y2
        << ',' << r.lane_name << ',' << (r.wrong_lane ? "True" : "False")
        << ",wrong_lane," << r.run_id << ','
        << (r.confirmed_violation ? "True" : "False") << '\n';
  }
}

void write_summary_csv(const std::string& path, const std::vector<DetRow>& detail) {
  struct Agg {
    int first = INT_MAX;
    int last = INT_MIN;
    int count = 0;
    std::set<int> runs;
    std::set<std::string> lanes;
  };
  std::map<std::tuple<int, std::string, std::string>, Agg> groups;
  for (const auto& row : detail) {
    auto& agg = groups[{row.track_id, row.class_name, "wrong_lane"}];
    agg.first = std::min(agg.first, row.frame);
    agg.last = std::max(agg.last, row.frame);
    agg.count += 1;
    agg.runs.insert(row.run_id);
    agg.lanes.insert(row.lane_name);
  }

  std::ofstream out(path);
  if (!out) throw std::runtime_error("Không ghi được " + path);
  out << "track_id,class_name,violation_type,first_frame,last_frame,"
         "violation_frames,violation_runs,lanes_used\n";
  for (const auto& [key, agg] : groups) {
    out << std::get<0>(key) << ',' << std::get<1>(key) << ',' << std::get<2>(key)
        << ',' << agg.first << ',' << agg.last << ',' << agg.count << ','
        << agg.runs.size() << ',' << join_set(agg.lanes) << '\n';
  }
}

int export_clips(const AppConfig& cfg, const std::vector<Lane>& lanes,
                 const std::vector<DetRow>& detail) {
  if (detail.empty()) return 0;
  if (is_stream_source(cfg.source)) {
    std::cout << "Bỏ qua xuất đoạn video: nguồn trực tiếp không tua lại được (tệp CSV vẫn đầy đủ).\n";
    return 0;
  }

  cv::VideoCapture cap(cfg.source);
  if (!cap.isOpened()) throw std::runtime_error("Không mở được video để xuất đoạn video");

  const double fps_raw = cap.get(cv::CAP_PROP_FPS);
  const double fps = fps_raw > 0 ? fps_raw : 25.0;
  const int width = int(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int height = int(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

  const fs::path clips_dir = fs::path(cfg.out_dir) / "clips";
  fs::create_directories(clips_dir);

  // Sắp theo mã theo dõi và run để các lượt 1, 2, ... đúng thứ tự thời gian trong từng mã.
  std::vector<const DetRow*> rows;
  rows.reserve(detail.size());
  for (const auto& row : detail) rows.push_back(&row);
  std::stable_sort(rows.begin(), rows.end(), [](const DetRow* a, const DetRow* b) {
    if (a->track_id != b->track_id) return a->track_id < b->track_id;
    if (a->run_id != b->run_id) return a->run_id < b->run_id;
    return a->frame < b->frame;
  });

  int clips = 0;
  size_t index = 0;
  std::map<int, int> run_ordinals;
  while (index < rows.size()) {
    const int track_id = rows[index]->track_id;
    const int run_id = rows[index]->run_id;
    const std::string class_name = rows[index]->class_name;
    size_t end = index;
    std::map<int, DetRow> by_frame;
    while (end < rows.size() && rows[end]->track_id == track_id &&
           rows[end]->run_id == run_id && rows[end]->class_name == class_name) {
      by_frame[rows[end]->frame] = *rows[end];
      ++end;
    }

    const int event = ++run_ordinals[track_id];
    const int start_frame = by_frame.begin()->first;
    const int last_frame = by_frame.rbegin()->first;
    const std::string stem = "id_" + std::to_string(track_id) + "_" + class_name +
                             "_wrong_lane_event" + std::to_string(event) + ".mp4";
    const fs::path out_path = clips_dir / stem;

    cv::VideoWriter writer(out_path.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(width, height));
    if (!writer.isOpened()) {
      std::cerr << "Không tạo được đoạn video: " << out_path << "\n";
      index = end;
      continue;
    }

    for (int frame_id = start_frame; frame_id <= last_frame; ++frame_id) {
      cap.set(cv::CAP_PROP_POS_FRAMES, frame_id - 1);
      cv::Mat frame;
      if (!cap.read(frame)) continue;
      const auto it = by_frame.find(frame_id);
      if (it != by_frame.end()) annotate(frame, lanes, it->second, event);
      writer.write(frame);
    }
    writer.release();
    ++clips;
    std::cout << "Đã ghi đoạn video " << clips << ": " << stem << "\n";
    index = end;
  }
  cap.release();
  return clips;
}

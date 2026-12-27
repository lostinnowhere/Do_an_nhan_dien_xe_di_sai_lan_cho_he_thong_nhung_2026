// Unit test tối giản (không cần framework ngoài) cho lõi C++.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "detector.hpp"
#include "lanes.hpp"
#include "tracker.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(std::abs((a) - (b)) <= (eps))

void test_hungarian() {
  const std::vector<std::vector<float>> cost = {{4, 1, 3}, {2, 0, 5}, {3, 2, 2}};
  const auto assign = hungarian(cost);
  CHECK(assign.size() == 3);
  CHECK(assign[0] == 1);
  CHECK(assign[1] == 0);
  CHECK(assign[2] == 2);

  const std::vector<std::vector<float>> rect = {{1, 9, 9}, {9, 2, 9}};
  const auto assign2 = hungarian(rect);
  CHECK(assign2[0] == 0);
  CHECK(assign2[1] == 1);

  CHECK(hungarian({}).empty());
}

void test_letterbox() {
  const cv::Mat img(360, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  const Letterbox lb = letterbox(img, 640);
  CHECK(lb.image.rows == 640);
  CHECK(lb.image.cols == 640);
  CHECK_NEAR(lb.scale, 1.0f, 1e-4f);
  CHECK_NEAR(lb.pad_x, 0.0f, 0.01f);
  CHECK_NEAR(lb.pad_y, 140.0f, 0.01f);
  const Letterbox rect = letterbox(img, 384, 320);
  CHECK(rect.image.rows == 384 && rect.image.cols == 320);
  CHECK_NEAR(rect.scale, 0.5f, 1e-4f);
  CHECK_NEAR(rect.pad_y, 102.f, 0.01f);
}

void test_decode_and_nms() {
  // 2 anchor, 6 kênh = 4 box + 2 lớp; scale 1, pad 0.
  std::vector<float> data(6 * 2, 0.f);
  // anchor 0: box (100,100,50,50), lớp 1, score 0.9
  data[0 * 2 + 0] = 125;
  data[1 * 2 + 0] = 125;
  data[2 * 2 + 0] = 50;
  data[3 * 2 + 0] = 50;
  data[(4 + 1) * 2 + 0] = 0.9f;
  data[(4 + 0) * 2 + 0] = 0.1f;
  // anchor 1: gần trùng anchor 0, score 0.8 -> bị NMS loại
  data[0 * 2 + 1] = 126;
  data[1 * 2 + 1] = 126;
  data[2 * 2 + 1] = 50;
  data[3 * 2 + 1] = 50;
  data[(4 + 1) * 2 + 1] = 0.8f;
  data[(4 + 0) * 2 + 1] = 0.05f;

  const std::vector<std::string> names = {"person", "car"};
  const auto dets = decode_yolo(data.data(), 6, 2, 640, 1.f, 0.f, 0.f, 0.25f, 0.5f, names);
  CHECK(dets.size() == 1);
  if (!dets.empty()) {
    CHECK(dets[0].class_name == "car");
    CHECK_NEAR(dets[0].box.x, 100.f, 0.01f);
    CHECK_NEAR(dets[0].box.y, 100.f, 0.01f);
    CHECK_NEAR(dets[0].box.width, 50.f, 0.01f);
    CHECK_NEAR(dets[0].box.height, 50.f, 0.01f);
  }
  // Ngưỡng cao hơn mọi score -> không còn detection.
  const auto none = decode_yolo(data.data(), 6, 2, 640, 1.f, 0.f, 0.f, 0.95f, 0.5f, names);
  CHECK(none.empty());
}

void test_tracker_keeps_id() {
  ByteTracker tracker;
  std::vector<Detection> dets(1);
  dets[0].class_id = 2;
  dets[0].class_name = "car";
  dets[0].score = 0.9f;
  dets[0].box = cv::Rect2f(100, 100, 50, 50);

  auto rows = tracker.update(dets, 1);
  CHECK(rows.empty());  // track mới chưa được kích hoạt

  dets[0].box = cv::Rect2f(105, 100, 50, 50);
  rows = tracker.update(dets, 2);
  CHECK(rows.size() == 1);
  if (!rows.empty()) CHECK(rows[0].track_id == 1);

  // Mất dấu quá max_lost (30 frame) -> track bị xóa, detection sau có ID mới.
  const std::vector<Detection> empty;
  for (int f = 3; f <= 42; ++f) tracker.update(empty, f);
  dets[0].box = cv::Rect2f(105, 100, 50, 50);
  tracker.update(dets, 43);  // tạo track mới (chưa kích hoạt)
  rows = tracker.update(dets, 44);
  CHECK(rows.size() == 1);
  if (!rows.empty()) CHECK(rows[0].track_id == 2);
}

void test_lane_rules() {
  const std::vector<Lane> lanes = {
      {"lane_1", {{0, 0}, {100, 0}, {100, 100}, {0, 100}}},
      {"lane_2", {{100, 0}, {200, 0}, {200, 100}, {100, 100}}},
  };
  const auto prepared = prepare_lanes(lanes);
  CHECK(get_lane_name(50, 50, prepared) == "lane_1");
  CHECK(get_lane_name(150, 50, prepared) == "lane_2");
  CHECK(get_lane_name(300, 50, prepared) == "unknown");

  CHECK(is_wrong_lane("car", "lane_1"));
  CHECK(!is_wrong_lane("motorbike", "lane_1"));
  CHECK(is_wrong_lane("motorbike", "lane_2"));
  CHECK(!is_wrong_lane("car", "lane_2"));
  CHECK(!is_wrong_lane("car", "lane_3"));
  CHECK(!is_wrong_lane("motorbike", "lane_3"));
  CHECK(!is_wrong_lane("others", "lane_1"));
  CHECK(!is_wrong_lane("car", "unknown"));

  // allowed_classes ghi đè mặc định theo tên làn.
  CHECK(is_wrong_lane("bus", "lane_2", {"car"}));
  CHECK(!is_wrong_lane("car", "lane_2", {"car"}));
  CHECK(!is_wrong_lane("motorbike", "lane_2", {"motorbike"}));
}

void test_load_lanes_allowed_classes() {
  const std::string path = "/tmp/laneguard_test_lanes.json";
  {
    std::ofstream out(path);
    out << R"([{"name":"lane_1","points":[[0,0],[100,0],[100,100],[0,100]]},{"name":"lane_2","points":[[100,0],[200,0],[200,100],[100,100]],"allowed_classes":["bus"]}])";
  }
  const auto lanes = load_lanes(path);
  CHECK(lanes.size() == 2);
  CHECK(lanes[1].allowed_classes.size() == 1);
  if (!lanes[1].allowed_classes.empty()) {
    CHECK(lanes[1].allowed_classes[0] == "bus");
  }

  {
    std::ofstream out(path);
    out << R"([{"name":"lane_1","points":[[0,0],[100,0],[100,100],[0,100]]},{"name":"lane_2","points":[[100,0],[200,0],[200,100],[100,100]],"allowed_classes":["ufo"]}])";
  }
  bool threw = false;
  try {
    load_lanes(path);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);

  {
    std::ofstream out(path);
    out << R"([{"name":"lane_1","points":[[0,0],[100,0],[100,100],[0,100]]},{"name":"lane_3","points":[[100,0],[200,0],[200,100],[100,100]]}])";
  }
  threw = false;
  try {
    load_lanes(path);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  std::remove(path.c_str());
}

void test_confirm_runs() {
  // y giảm theo frame để track di chuyển từ dưới lên (delta_y < -20).
  auto make = [](int track, int frame, const std::string& cls, const std::string& lane) {
    DetRow row;
    row.track_id = track;
    row.frame = frame;
    row.class_name = cls;
    row.lane_name = lane;
    row.y2 = 100.0f - 5.0f * (frame - 1);
    return row;
  };
  std::vector<DetRow> rows;
  for (int f = 1; f <= 12; ++f) rows.push_back(make(1, f, "car", "lane_1"));  // đủ -> xác nhận
  for (int f = 1; f <= 6; ++f) rows.push_back(make(2, f, "car", "lane_1"));   // thiếu
  for (int f = 8; f <= 13; ++f) rows.push_back(make(2, f, "car", "lane_1")); // gap -> run ngắn

  // Track 3: làn 2 khai báo chỉ cho xe buýt, car vẫn bị xác nhận.
  for (int f = 1; f <= 12; ++f) {
    DetRow row = make(3, f, "car", "lane_2");
    row.lane_allowed_classes = {"bus"};
    rows.push_back(row);
  }

  confirm_violations(rows, 10);
  int confirmed_track1 = 0;
  int confirmed_track2 = 0;
  int confirmed_track3 = 0;
  for (const auto& row : rows) {
    if (!row.confirmed_violation) continue;
    if (row.track_id == 1) ++confirmed_track1;
    else if (row.track_id == 2) ++confirmed_track2;
    else if (row.track_id == 3) ++confirmed_track3;
  }
  CHECK(confirmed_track1 == 12);
  CHECK(confirmed_track2 == 0);
  CHECK(confirmed_track3 == 12);
}

void test_confirm_direction_gate() {
  // Track 1: car sai lane_1, di chuyển từ dưới lên -> xác nhận.
  // Track 2: car sai lane_1, di chuyển từ trên xuống -> không xác nhận.
  std::vector<DetRow> rows;
  auto make = [](int track, int frame, const std::string& cls,
                 const std::string& lane, float y) {
    DetRow row;
    row.track_id = track;
    row.frame = frame;
    row.class_name = cls;
    row.lane_name = lane;
    row.y2 = y;
    return row;
  };
  for (int f = 1; f <= 12; ++f) {
    rows.push_back(make(1, f, "car", "lane_1", 100.0f - 5.0f * (f - 1)));
  }
  for (int f = 1; f <= 12; ++f) {
    rows.push_back(make(2, f, "car", "lane_1", 50.0f + 5.0f * (f - 1)));
  }
  confirm_violations(rows, 10);
  int confirmed_track1 = 0;
  int confirmed_track2 = 0;
  for (const auto& row : rows) {
    if (!row.confirmed_violation) continue;
    if (row.track_id == 1) ++confirmed_track1;
    else ++confirmed_track2;
  }
  CHECK(confirmed_track1 == 12);
  CHECK(confirmed_track2 == 0);
}

}  // namespace

int main() {
  test_hungarian();
  test_letterbox();
  test_decode_and_nms();
  test_tracker_keeps_id();
  test_lane_rules();
  test_load_lanes_allowed_classes();
  test_confirm_runs();
  test_confirm_direction_gate();

  if (g_failures > 0) {
    std::cerr << g_failures << " test FAILED\n";
    return 1;
  }
  std::cout << "Tất cả test C++ đạt\n";
  return 0;
}

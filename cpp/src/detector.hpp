#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

// Một kết quả phát hiện thô từ YOLO.
struct Detection {
  int class_id = -1;
  std::string class_name;
  float score = 0.f;
  cv::Rect2f box;  // x, y, w, h theo điểm ảnh của khung hình gốc
};

// Ảnh đã thay đổi kích thước và đệm (letterbox) về chiều cao × chiều rộng, kèm tham số để đổi tọa độ ngược lại.
struct Letterbox {
  cv::Mat image;
  float scale = 1.f;
  float pad_x = 0.f;
  float pad_y = 0.f;
};

Letterbox letterbox(const cv::Mat& bgr, int imgsz, int width = 0);

// Giải mã đầu ra YOLO11 [1, 4+C, N] và khử hộp trùng lặp (NMS). Tách riêng để kiểm thử đơn vị không cần mô hình.
std::vector<Detection> decode_yolo(const float* data, int channels, int anchors,
                                   int imgsz, float scale, float pad_x, float pad_y,
                                   float conf, float iou,
                                   const std::vector<std::string>& names);

// Khử hộp trùng lặp tham lam (NMS) theo điểm số; trả về chỉ số các khung bao được giữ.
std::vector<int> nms(const std::vector<cv::Rect2f>& boxes,
                     const std::vector<float>& scores, float iou_threshold);

// Tên lớp theo đúng thứ tự đầu ra của mô hình YOLO11n đã tinh chỉnh 6 lớp.
const std::vector<std::string>& model_class_names();

class Detector {
 public:
  Detector(const std::string& model_path, int imgsz, float conf, float iou,
           int threads = 0, int width = 0);
  ~Detector();
  std::vector<Detection> infer(const cv::Mat& bgr);

 private:
  struct OrtState;
  std::unique_ptr<OrtState> state_;
  int imgsz_;
  int width_;
  float conf_;
  float iou_;
  int threads_;
};

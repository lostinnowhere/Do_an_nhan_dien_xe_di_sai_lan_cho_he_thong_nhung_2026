#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

// Một detection thô từ YOLO.
struct Detection {
  int class_id = -1;
  std::string class_name;
  float score = 0.f;
  cv::Rect2f box;  // x, y, w, h theo pixel video gốc
};

// Ảnh đã resize + pad về H x W, kèm tham số để đổi toạ độ ngược lại.
struct Letterbox {
  cv::Mat image;
  float scale = 1.f;
  float pad_x = 0.f;
  float pad_y = 0.f;
};

Letterbox letterbox(const cv::Mat& bgr, int imgsz, int width = 0);

// Decode output YOLO11 [1, 4+C, N] + NMS. Tách riêng để unit test không cần model.
std::vector<Detection> decode_yolo(const float* data, int channels, int anchors,
                                   int imgsz, float scale, float pad_x, float pad_y,
                                   float conf, float iou,
                                   const std::vector<std::string>& names);

// NMS greedy theo điểm số; trả về chỉ số các box được giữ.
std::vector<int> nms(const std::vector<cv::Rect2f>& boxes,
                     const std::vector<float>& scores, float iou_threshold);

// Tên lớp theo đúng thứ tự output của model YOLOv11n fine-tune 6 lớp.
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

#include "detector.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

const std::vector<std::string>& model_class_names() {
  static const std::vector<std::string> names = {
      "bicycle", "bus", "car", "motorbike", "truck", "van"};
  return names;
}

Letterbox letterbox(const cv::Mat& bgr, int imgsz, int width) {
  if (bgr.empty()) throw std::runtime_error("Khung hình rỗng");
  if (!width) width = imgsz;
  const int w = bgr.cols;
  const int h = bgr.rows;
  const float scale = std::min(width / static_cast<float>(w), imgsz / static_cast<float>(h));
  const int new_w = std::max(1, static_cast<int>(std::round(w * scale)));
  const int new_h = std::max(1, static_cast<int>(std::round(h * scale)));

  Letterbox lb;
  lb.scale = scale;
  lb.pad_x = (width - new_w) / 2;
  lb.pad_y = (imgsz - new_h) / 2;
  lb.image = cv::Mat(imgsz, width, CV_8UC3, cv::Scalar(114, 114, 114));

  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(new_w, new_h));
  resized.copyTo(lb.image(cv::Rect(static_cast<int>(lb.pad_x), static_cast<int>(lb.pad_y), new_w, new_h)));
  return lb;
}

std::vector<int> nms(const std::vector<cv::Rect2f>& boxes,
                     const std::vector<float>& scores, float iou_threshold) {
  std::vector<int> order(boxes.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });

  std::vector<int> keep;
  std::vector<char> suppressed(boxes.size(), 0);
  for (int i : order) {
    if (suppressed[i]) continue;
    keep.push_back(i);
    for (int j : order) {
      if (j == i || suppressed[j]) continue;
      const cv::Rect2f& a = boxes[i];
      const cv::Rect2f& b = boxes[j];
      const float x1 = std::max(a.x, b.x);
      const float y1 = std::max(a.y, b.y);
      const float x2 = std::min(a.x + a.width, b.x + b.width);
      const float y2 = std::min(a.y + a.height, b.y + b.height);
      const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
      const float uni = a.area() + b.area() - inter;
      if (uni > 0.f && inter / uni > iou_threshold) suppressed[j] = 1;
    }
  }
  return keep;
}

std::vector<Detection> decode_yolo(const float* data, int channels, int anchors,
                                   int imgsz, float scale, float pad_x, float pad_y,
                                   float conf, float iou,
                                   const std::vector<std::string>& names) {
  (void)imgsz;
  if (data == nullptr || channels < 5 || anchors <= 0) {
    throw std::runtime_error("Tensor YOLO không hợp lệ");
  }
  const int classes = channels - 4;

  std::vector<Detection> raw;
  for (int a = 0; a < anchors; ++a) {
    int best = -1;
    float best_score = conf;
    for (int c = 0; c < classes; ++c) {
      const float score = data[(4 + c) * anchors + a];
      if (score > best_score) {
        best_score = score;
        best = c;
      }
    }
    if (best < 0) continue;

    const float cx = data[0 * anchors + a];
    const float cy = data[1 * anchors + a];
    const float w = data[2 * anchors + a];
    const float h = data[3 * anchors + a];

    // Đổi tọa độ từ ảnh đệm (letterbox) về điểm ảnh của khung hình gốc.
    const float x1 = std::max(0.f, (cx - w / 2.f - pad_x) / scale);
    const float y1 = std::max(0.f, (cy - h / 2.f - pad_y) / scale);
    const float x2 = std::max(0.f, (cx + w / 2.f - pad_x) / scale);
    const float y2 = std::max(0.f, (cy + h / 2.f - pad_y) / scale);

    Detection det;
    det.class_id = best;
    det.class_name = best < static_cast<int>(names.size()) ? names[best] : std::to_string(best);
    det.score = best_score;
    det.box = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
    if (det.box.width > 0.f && det.box.height > 0.f) raw.push_back(std::move(det));
  }

  // Khử hộp trùng lặp (NMS) riêng từng lớp (giống mặc định của Ultralytics khi agnostic=False).
  std::vector<Detection> result;
  for (int c = 0; c < classes; ++c) {
    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<int> source;
    for (size_t i = 0; i < raw.size(); ++i) {
      if (raw[i].class_id != c) continue;
      boxes.push_back(raw[i].box);
      scores.push_back(raw[i].score);
      source.push_back(static_cast<int>(i));
    }
    for (int k : nms(boxes, scores, iou)) result.push_back(raw[source[k]]);
  }
  return result;
}

struct Detector::OrtState {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "laneguard"};
  Ort::Session session{nullptr};
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::vector<const char*> input_ptrs;
  std::vector<const char*> output_ptrs;
};

Detector::Detector(const std::string& model_path, int imgsz, float conf, float iou,
                   int threads, int width)
    : state_(std::make_unique<OrtState>()),
      imgsz_(imgsz),
      width_(width ? width : imgsz),
      conf_(conf),
      iou_(iou),
      threads_(threads) {
  if (imgsz_ <= 0 || imgsz_ % 32 != 0 || width_ <= 0 || width_ % 32 != 0) {
    throw std::runtime_error("Kích thước ảnh đầu vào (imgsz) phải là bội số của 32");
  }
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (threads_ > 0) {
    options.SetIntraOpNumThreads(threads_);
    options.SetInterOpNumThreads(1);
  }
  try {
    state_->session = Ort::Session(state_->env, model_path.c_str(), options);
  } catch (const Ort::Exception& exc) {
    throw std::runtime_error("Không mở được mô hình ONNX: " + std::string(exc.what()));
  }

  // Mô hình xuất ra thường cố định kích thước đầu vào (ví dụ 640×640). Báo lỗi rõ ràng
  // thay vì để ONNX Runtime báo "Got: 416 Expected: 640" khi suy luận.
  const auto input_shape = state_->session.GetInputTypeInfo(0)
                               .GetTensorTypeAndShapeInfo()
                               .GetShape();
  if (input_shape.size() == 4 && input_shape[2] > 0 && input_shape[3] > 0 &&
      (input_shape[2] != imgsz_ || input_shape[3] != width_)) {
    throw std::runtime_error(
        "Mô hình ONNX cố định " + std::to_string(input_shape[3]) + "×" +
        std::to_string(input_shape[2]) + "; dùng --imgsz " +
        std::to_string(input_shape[2]) + "x" + std::to_string(input_shape[3]));
  }

  Ort::AllocatorWithDefaultOptions allocator;
  for (size_t i = 0; i < state_->session.GetInputCount(); ++i) {
    auto name = state_->session.GetInputNameAllocated(i, allocator);
    state_->input_names.emplace_back(name.get());
  }
  for (size_t i = 0; i < state_->session.GetOutputCount(); ++i) {
    auto name = state_->session.GetOutputNameAllocated(i, allocator);
    state_->output_names.emplace_back(name.get());
  }
  for (auto& name : state_->input_names) state_->input_ptrs.push_back(name.c_str());
  for (auto& name : state_->output_names) state_->output_ptrs.push_back(name.c_str());
}

Detector::~Detector() = default;

std::vector<Detection> Detector::infer(const cv::Mat& bgr) {
  const Letterbox lb = letterbox(bgr, imgsz_, width_);

  cv::Mat rgb;
  cv::cvtColor(lb.image, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

  std::vector<float> blob(static_cast<size_t>(3) * imgsz_ * width_);
  std::vector<cv::Mat> channels;
  cv::split(rgb, channels);
  const size_t plane = static_cast<size_t>(imgsz_) * width_;
  for (int c = 0; c < 3; ++c) {
    std::memcpy(blob.data() + c * plane, channels[c].ptr<float>(), sizeof(float) * plane);
  }

  const std::array<int64_t, 4> shape{1, 3, imgsz_, width_};
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto tensor = Ort::Value::CreateTensor<float>(
      memory, blob.data(), blob.size(), shape.data(), shape.size());

  std::vector<Ort::Value> outputs;
  try {
    outputs = state_->session.Run(
        Ort::RunOptions{nullptr}, state_->input_ptrs.data(), &tensor, 1,
        state_->output_ptrs.data(), state_->output_ptrs.size());
  } catch (const Ort::Exception& exc) {
    throw std::runtime_error("Lỗi suy luận ONNX: " + std::string(exc.what()));
  }

  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  const auto out_shape = info.GetShape();
  if (out_shape.size() != 3 || out_shape[0] != 1) {
    throw std::runtime_error("Đầu ra ONNX không đúng dạng mong đợi [1, 4+C, N]");
  }
  const float* data = outputs[0].GetTensorData<float>();
  return decode_yolo(data, static_cast<int>(out_shape[1]), static_cast<int>(out_shape[2]),
                     imgsz_, lb.scale, lb.pad_x, lb.pad_y, conf_, iou_, model_class_names());
}

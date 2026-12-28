#pragma once

#include <string>
#include <vector>

#include "config.hpp"
#include "lanes.hpp"

// Ghi CSV chi tiết (chỉ các dòng đã xác nhận) và CSV tổng hợp theo mã theo dõi.
void write_detail_csv(const std::string& path, const std::vector<DetRow>& rows);
void write_summary_csv(const std::string& path, const std::vector<DetRow>& detail);

// Xuất đoạn video cho từng chuỗi vi phạm liên tiếp. Trả về số đoạn video đã ghi.
// Chỉ hỗ trợ tệp video (nguồn trực tiếp không tua lại được).
int export_clips(const AppConfig& cfg, const std::vector<Lane>& lanes,
                 const std::vector<DetRow>& detail);

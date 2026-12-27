#pragma once

#include <string>
#include <vector>

#include "config.hpp"
#include "lanes.hpp"

// Ghi CSV chi tiết (chỉ các dòng đã xác nhận) và CSV tổng hợp theo track.
void write_detail_csv(const std::string& path, const std::vector<DetRow>& rows);
void write_summary_csv(const std::string& path, const std::vector<DetRow>& detail);

// Xuất clip cho từng đoạn vi phạm liên tiếp. Trả về số clip đã ghi.
// Chỉ hỗ trợ nguồn file (stream sống không tua lại được).
int export_clips(const AppConfig& cfg, const std::vector<Lane>& lanes,
                 const std::vector<DetRow>& detail);

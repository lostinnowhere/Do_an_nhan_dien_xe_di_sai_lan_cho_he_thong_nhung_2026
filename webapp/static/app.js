const state = {
  config: null,
  activeJob: null,
  timer: null,
  pollErrors: 0,
  busy: false,
  job: null,
  eventKeys: new Set(),
  selectedSource: null,
};

const LANE_COUNT = 2;
const vehicleLabels = {
  bicycle: "Xe đạp",
  bus: "Xe buýt",
  car: "Ô tô",
  motorbike: "Xe máy",
  truck: "Xe tải",
  van: "Xe van",
};

// Trạng thái bộ vẽ làn: hình thang đường + các điểm chia làn kéo được trên
// chính video xem trước đang phát (không tách khung hình, không chọn khung hình thủ công).
// Cố định 2 làn: lane_1 (phải nhất) và lane_2.
const laneState = {
  kind: null,          // "sample" | "upload" | "live"
  file: null,
  url: null,
  label: "",
  width: 0,
  height: 0,
  count: LANE_COUNT,   // cố định 2 làn
  corners: null,       // { topLeft, topRight, bottomRight, bottomLeft } theo pixel của khung hình
  topT: [],            // vị trí điểm trên cạnh trên (0..1, trái -> phải)
  bottomT: [],
  dragging: null,      // { row: "top"|"bottom", index }
  hover: null,
  previewUrl: null,    // URL đối tượng của video xem trước (cần thu hồi)
  previewActive: false,
  showSource: false,
  loading: false,
  token: 0,
};

const $ = (id) => document.getElementById(id);

const els = {
  form: $("job-form"),
  video: $("video"),
  dropzone: $("dropzone"),
  fileName: $("file-name"),
  maxUpload: $("max-upload"),
  minFrames: $("min-frames"),
  maxFrames: $("max-frames"),
  resetTrapezoid: $("reset-trapezoid"),
  confirmLanes: $("confirm-lanes"),
  laneError: $("lane-error"),
  laneEditor: $("lane-editor"),
  laneStage: $("lane-stage"),
  lanePreview: $("lane-preview"),
  processedPreview: $("processed-preview"),
  processedNote: $("processed-note"),
  previewToggle: $("preview-toggle"),
  lanePlayerNote: $("lane-player-note"),
  laneCanvas: $("lane-canvas"),
  sample: $("sample"),
  lanesPanel: $("lanes-panel"),
  liveSources: $("live-sources"),
  refreshLive: $("refresh-live"),
  formError: $("form-error"),
  statusPanel: $("status-panel"),
  statusEyebrow: $("status-eyebrow"),
  statusTitle: $("status-title"),
  statusPercent: $("status-percent"),
  progressTrack: $("progress-track"),
  statusMessage: $("status-message"),
  jobError: $("job-error"),
  framesOnly: $("frames-only"),
  framesCount: $("frames-count"),
  outputState: $("output-state"),
  outputEmpty: $("output-empty"),
  stopRun: $("stop-run"),
  results: $("results"),
  stats: $("stats"),
  summaryBody: $("summary-body"),
  summaryEmpty: $("summary-empty"),
  clips: $("clips"),
  clipsEmpty: $("clips-empty"),
  downloadSummary: $("download-summary"),
  newRun: $("new-run"),
};

function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return new Intl.NumberFormat("vi-VN").format(Number(value));
}

function vehicleLabel(value) {
  return vehicleLabels[value] || value || "Không rõ loại xe";
}

function laneLabels(value) {
  return String(value ?? "—").replace(/\blane_(\d+)\b/g, "làn $1");
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / 1024 ** index;
  return `${value.toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return "—";
  const total = Number(seconds);
  if (total < 60) return `${total.toFixed(1)} s`;
  const minutes = Math.floor(total / 60);
  const rest = Math.round(total % 60);
  return `${minutes} ph ${rest} s`;
}

function stageLabel(stage) {
  const labels = {
    queued: "Đang chờ xử lý",
    probing: "Đang đọc video",
    tracking: "Đang phát hiện và theo dõi phương tiện",
    rules: "Đang tổng hợp kết quả",
    clips: "Đang tạo đoạn video được đánh dấu",
    done: "Hoàn tất",
  };
  return labels[stage] || "Đang xử lý";
}

async function readJson(response) {
  const text = await response.text();
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text || response.statusText };
  }
}

function errorMessage(payload) {
  const detail = payload && payload.detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => item.msg || String(item)).join("; ");
  }
  if (typeof detail === "string" && detail.trim()) return detail;
  return "Có lỗi xảy ra. Thử lại.";
}

function showFormError(message) {
  els.formError.textContent = message;
  els.formError.hidden = false;
}

function clearFormError() {
  els.formError.textContent = "";
  els.formError.hidden = true;
}

function showJobError(message) {
  els.jobError.textContent = message;
  els.jobError.hidden = false;
}

function clearJobError() {
  els.jobError.textContent = "";
  els.jobError.hidden = true;
}

function showLaneError(message) {
  els.laneError.textContent = message;
  els.laneError.hidden = false;
}

function clearLaneError() {
  els.laneError.textContent = "";
  els.laneError.hidden = true;
}

function setBusy(busy) {
  state.busy = busy;
  if (!busy) stopProcessedPreview();
  els.sample.disabled = busy || !state.config || !state.config.sample_available;
  els.video.disabled = busy;
  els.resetTrapezoid.disabled = busy || !state.selectedSource || !laneState.corners;
  els.confirmLanes.disabled = busy || !state.selectedSource || !laneState.corners;
  for (const radio of document.querySelectorAll('input[name="live-source"]')) {
    radio.disabled = busy || radio.dataset.selectable === "0";
  }
  for (const input of [els.minFrames, els.maxFrames]) {
    input.disabled = busy;
  }
}

function selectedVideo() {
  return els.video.files && els.video.files[0] ? els.video.files[0] : null;
}

function updateFileName() {
  const file = selectedVideo();
  els.fileName.textContent = file ? `${file.name} · ${formatBytes(file.size)}` : "Chưa chọn tệp";
}

function stopPolling() {
  if (state.timer) {
    clearTimeout(state.timer);
    state.timer = null;
  }
}

function resetStatus(title, message, percent) {
  els.statusPanel.hidden = false;
  els.statusEyebrow.textContent = "Đang xử lý";
  els.statusTitle.textContent = title;
  if (els.statusPercent) {
    els.statusPercent.hidden = false;
    els.statusPercent.textContent = `${Math.round(percent)}%`;
  }
  els.progressTrack.hidden = false;
  els.framesOnly.hidden = true;
  els.progressTrack.value = Math.round(percent);
  els.statusMessage.textContent = message;
  clearJobError();
}

function setOutputState(status) {
  if (!els.outputState) return;
  const map = {
    queued: ["Đang chờ", "running"],
    running: ["Đang chạy", "running"],
    cancelling: ["Đang dừng", "stopped"],
    cancelled: ["Đã dừng", "stopped"],
    done: ["Hoàn tất", "done"],
    error: ["Lỗi", "error"],
  };
  const [label, css] = map[status] || ["Chưa chạy", ""];
  els.outputState.textContent = label;
  els.outputState.className = `output-state ${css}`.trim();
}

function updateStatus(job) {
  const progress = job.progress || {};
  const percent = Math.max(0, Math.min(100, Number(progress.percent) || 0));
  const status = job.status || "running";
  const live = job.video?.is_live ?? (job.source === "camera" && !state.selectedSource?.offline);

  els.statusPanel.hidden = false;
  setOutputState(status);

  if (["queued", "running", "cancelling"].includes(status)) {
    els.stopRun.hidden = false;
    els.stopRun.disabled = status === "cancelling";
    els.stopRun.textContent = status === "cancelling" ? "Đang dừng…" : "Dừng";
  } else {
    els.stopRun.hidden = true;
    els.stopRun.disabled = false;
    els.stopRun.textContent = "Dừng";
  }

  els.statusMessage.textContent = progress.message || "Đang xử lý…";
  if (status === "cancelled") {
    els.statusMessage.textContent = "Đã dừng theo yêu cầu.";
  } else if (status === "cancelling") {
    els.statusMessage.textContent = "Đang dừng sau khung hình hiện tại…";
  }
  if (els.statusPercent) els.statusPercent.hidden = live;
  els.progressTrack.hidden = live;
  els.framesOnly.hidden = !live;

  if (live) {
    const frame = Number(
      progress.frame ?? (job.video && job.video.frames_processed) ?? 0,
    );
    els.framesCount.textContent = formatNumber(frame);
  } else {
    els.progressTrack.value = Math.round(percent);
    if (els.statusPercent) els.statusPercent.textContent = `${Math.round(percent)}%`;
  }

  if (status === "done") {
    els.statusEyebrow.textContent = "Hoàn tất";
    els.statusTitle.textContent = "Đã phân tích xong";
  } else if (status === "error") {
    els.statusEyebrow.textContent = "Lỗi";
    els.statusTitle.textContent = "Không xử lý được video";
  } else if (status === "cancelled") {
    els.statusEyebrow.textContent = "Đã dừng";
    els.statusTitle.textContent = "Người dùng đã dừng";
  } else if (status === "cancelling") {
    els.statusEyebrow.textContent = "Đang dừng";
    els.statusTitle.textContent = "Đang dừng phiên xử lý…";
  } else if (status === "queued") {
    els.statusEyebrow.textContent = "Trong hàng đợi";
    els.statusTitle.textContent = "Đang chờ xử lý";
  } else {
    els.statusEyebrow.textContent = "Đang xử lý";
    els.statusTitle.textContent = stageLabel(progress.stage);
  }
}

async function loadConfig() {
  try {
    const response = await fetch("/api/config", { cache: "no-store" });
    const config = await readJson(response);
    if (!response.ok) throw new Error(errorMessage(config));
    state.config = config;
    els.maxUpload.textContent = String(config.max_upload_mb);
    els.minFrames.value = String(config.min_frames);
    els.maxFrames.value = String(config.default_max_frames ?? 0);
    els.sample.disabled = !config.sample_available;
  } catch (error) {
    els.sample.disabled = true;
    showFormError(`Không tải được cấu hình: ${error.message}`);
  }
}

async function startJob(url, options) {
  stopPolling();
  clearFormError();
  clearJobError();
  els.outputEmpty.hidden = true;
  els.downloadSummary.hidden = true;
  els.clips.replaceChildren();
  const stats = document.getElementById("summary-stats");
  if (stats) stats.innerHTML = "";
  els.summaryBody.replaceChildren();
  els.clipsEmpty.hidden = true;
  els.summaryEmpty.hidden = true;
  state.eventKeys = new Set();
  // Giới hạn bộ đệm bằng chứng: chỉ giữ khóa lượt gần đây (tối đa 50)
  if (state.eventKeys.size > 50) {
    const keys = Array.from(state.eventKeys);
    // Xóa một nửa cũ nhất
    const toRemove = keys.slice(0, 25);
    toRemove.forEach(k => state.eventKeys.delete(k));
  }
  state.job = null;
  resetStatus("Đang tạo phiên xử lý", "Đang gửi dữ liệu lên máy chủ…", 0);
  setOutputState("queued");
  setBusy(true);

  try {
    const response = await fetch(url, options);
    const job = await readJson(response);
    if (!response.ok) throw new Error(errorMessage(job));
    if (!job.id) throw new Error("Máy chủ không trả về mã phiên xử lý");

    state.activeJob = job.id;
    state.pollErrors = 0;
    els.newRun.hidden = false;
    updateStatus(job);
    schedulePoll(700);
  } catch (error) {
    setBusy(false);
    setOutputState("error");
    els.statusEyebrow.textContent = "Lỗi";
    els.statusTitle.textContent = "Không tạo được phiên xử lý";
    els.statusMessage.textContent = "";
    showJobError(error.message);
  }
}

function schedulePoll(delay = 1000) {
  stopPolling();
  state.timer = setTimeout(pollJob, delay);
  // Tránh hỏi trạng thái mãi nếu phiên xử lý bị kẹt
  if (!state.pollTimeout) state.pollTimeout = Date.now() + 300000; // tối đa 5 phút
  if (Date.now() - (state.pollStart || Date.now()) > 300000) {
    setBusy(false);
    setOutputState("error");
    showJobError("Quá thời gian chờ cập nhật trạng thái. Vui lòng thử lại.");
    return;
  }
}

async function pollJob() {
  if (!state.activeJob) return;
  const jobId = state.activeJob;

  try {
    const response = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
    const job = await readJson(response);
    if (!response.ok) throw new Error(errorMessage(job));
    if (state.activeJob !== jobId) return;

    state.pollErrors = 0;
    state.job = job;
    updateStatus(job);
    renderLive(job);

    if (job.status === "done" || job.status === "cancelled") {
      setBusy(false);
      return;
    }
    if (job.status === "error") {
      setBusy(false);
      showJobError(job.error || "Quá trình xử lý dừng mà không có thông báo.");
      return;
    }
    schedulePoll();
  } catch (error) {
    state.pollErrors += 1;
    if (state.pollErrors >= 4) {
      setBusy(false);
      setOutputState("error");
      showJobError(`Mất kết nối tới máy chủ: ${error.message}`);
      return;
    }
    schedulePoll(1600);
  }
}

function statCard(label, value, note, warning = false) {
  const card = document.createElement("div");
  card.className = "stat";

  const labelEl = document.createElement("p");
  labelEl.className = "stat-label";
  labelEl.textContent = label;

  const valueEl = document.createElement("p");
  valueEl.className = "stat-value";
  valueEl.textContent = value;

  const noteEl = document.createElement("p");
  noteEl.className = warning ? "stat-note stat-warning" : "stat-note";
  noteEl.textContent = note;

  card.append(labelEl, valueEl, noteEl);
  return card;
}

function renderStats(metrics) {
  const rate = metrics.end_to_end_fps ?? metrics.fps;
  const fps = rate != null ? `${formatNumber(Number(rate.toFixed(2)))} FPS` : "—";
  const live = metrics.decoded_fps != null;
  const failed = metrics.failed_clips ?? 0;
  const missing = metrics.dropped_evidence_total ?? 0;
  const skipped = metrics.dropped_inference_total ?? 0;
  const pending = Math.max(0, metrics.violation_events - metrics.clips - failed);
  const provisional = metrics.provisional_events
    ? ` · ${formatNumber(metrics.provisional_events)} lượt tạm đánh dấu` : "";
  const issues = [];
  if (failed) issues.push(`${formatNumber(failed)} đoạn lỗi`);
  if (missing) issues.push(`Thiếu ${formatNumber(missing)} khung hình`);
  const saved = metrics.encoded_total != null
    ? `Đã lưu ${formatNumber(metrics.encoded_total)} khung hình`
    : "Không có lỗi xuất video";
  const display = metrics.preview_fps > 0
    ? ` · Hiển thị ${formatNumber(Number(metrics.preview_fps.toFixed(1)))} FPS` : "";
  const summaryStats = document.getElementById("summary-stats");
  if (!summaryStats) return;
  summaryStats.innerHTML = "";
  summaryStats.append(
    statCard(
      "Lượt được đánh dấu",
      formatNumber(metrics.violation_events),
      live
        ? (pending ? `${formatNumber(pending)} lượt đang ghi hoặc chờ xuất`
          : `Đã xử lý ${formatNumber(metrics.frames_processed)} khung hình`)
        : `${formatNumber(metrics.violation_tracks)} phương tiện${provisional}`,
    ),
    statCard(
      "Đoạn video đã xuất",
      formatNumber(metrics.clips),
      issues.join(" · ") || (live ? saved : `${formatNumber(metrics.violation_frames)} khung hình được đánh dấu`),
      issues.length > 0,
    ),
    statCard(
      "Tốc độ xử lý",
      fps,
      live
        ? `Đọc ${formatNumber(Number(metrics.decoded_fps.toFixed(2)))} FPS${display} · Bỏ qua ${formatNumber(skipped)} khung hình`
        : `Thời gian xử lý: ${formatDuration(metrics.elapsed_sec)}`,
      live && skipped > 0,
    ),
  );
}

function renderSummary(rows) {
  els.summaryBody.replaceChildren();
  const list = Array.isArray(rows) ? rows : [];
  els.summaryEmpty.hidden = list.length > 0;
  for (const row of list) {
    const tr = document.createElement("tr");
    const values = [
      `#${row.track_id}`,
      vehicleLabel(row.class_name),
      row.first_frame,
      row.last_frame,
      row.violation_frames,
      row.violation_runs,
      laneLabels(row.lanes_used),
    ];
    for (const value of values) {
      const td = document.createElement("td");
      td.textContent = String(value ?? "—");
      tr.append(td);
    }
    els.summaryBody.append(tr);
  }
}

function clipCard(event) {
  const card = document.createElement("article");
  card.className = "clip-card";
  if (event.clip) card.dataset.clip = event.clip;

  const video = document.createElement("video");
  video.controls = true;
  video.preload = "metadata";
  video.playsInline = true;
  if (event.poster || event.thumbnail_url) {
    video.poster = event.thumbnail_url || event.poster;
  }
  if (event.clip_url) {
    const source = document.createElement("source");
    source.src = event.clip_url;
    source.type = "video/mp4";
    video.append(source);
  }
  video.setAttribute(
    "aria-label",
    `Đoạn được đánh dấu của mã theo dõi ${event.track_id}, loại ${vehicleLabel(event.class_name)}, lượt ${event.event}`,
  );

  const body = document.createElement("div");
  body.className = "clip-body";

  const title = document.createElement("p");
  title.className = "clip-title";
  title.textContent = `Mã theo dõi #${event.track_id} · ${vehicleLabel(event.class_name)} · Lượt ${event.event}`;

  const meta = document.createElement("p");
  meta.className = "clip-meta";
  meta.textContent = `Khung hình ${event.first_frame}–${event.last_frame} · ${formatNumber(event.frames)} khung hình`;
  if (event.incomplete) {
    meta.textContent += event.encoded != null
      ? ` · Đã lưu ${formatNumber(event.encoded)}/${formatNumber(event.frames)} khung hình`
      : " · Đoạn video thiếu khung hình";
  }

  const media = document.createElement("div");
  media.className = "clip-media";

  const download = document.createElement("a");
  download.className = "clip-download";
  download.href = event.clip_url || "#";
  download.download = event.clip || "";
  download.title = "Tải đoạn video";
  download.setAttribute("aria-label", `Tải đoạn video được đánh dấu của mã theo dõi ${event.track_id}`);
  download.textContent = "↓";

  media.append(video, download);
  body.append(title, meta);
  card.append(media, body);
  return card;
}

function syncPreviewToggle() {
  const image = els.processedPreview;
  const canSwitch =
    image.hasAttribute("src") &&
    laneState.kind === "live" &&
    state.job?.video?.is_live === true &&
    Boolean(els.lanePreview.querySelector("iframe"));
  if (!canSwitch) laneState.showSource = false;
  els.laneStage.classList.toggle("show-source", canSwitch && laneState.showSource);
  els.previewToggle.hidden = !canSwitch;
  els.previewToggle.setAttribute("aria-pressed", String(canSwitch && laneState.showSource));
  els.previewToggle.textContent = laneState.showSource
    ? "Xem khung phân tích"
    : "Xem nguồn trực tiếp";
}

function stopProcessedPreview() {
  const image = els.processedPreview;
  if (!image.hasAttribute("src")) return;
  image.removeAttribute("src");
  image.hidden = els.processedNote.hidden = true;
  laneState.showSource = false;
  syncPreviewToggle();
  $("lanes-title").textContent = "Vẽ làn đường";
  const video = els.lanePreview.querySelector("video");
  if (video) video.play().catch(() => {});
}

els.previewToggle.addEventListener("click", () => {
  laneState.showSource = !laneState.showSource;
  syncPreviewToggle();
});

els.processedPreview.addEventListener("load", () => {
  if (!els.processedPreview.hasAttribute("src") || !els.processedPreview.hidden) return;
  els.lanePreview.querySelector("video")?.pause();
  els.processedPreview.hidden = els.processedNote.hidden = false;
  syncPreviewToggle();
  $("lanes-title").textContent = "Đang theo dõi phương tiện";
});
els.processedPreview.addEventListener("error", stopProcessedPreview);

function renderLive(job) {
  if (job.status === "running" && job.preview_url) {
    els.processedNote.textContent = job.video?.is_live
      ? "Khung xanh lá: xe đang theo dõi. Khung đỏ: lượt đã được đánh dấu theo thời gian quan sát."
      : "Khung xanh lá: xe đang theo dõi. Khung đỏ: xe tạm đánh dấu. Hệ thống kiểm tra lại hướng đi khi kết thúc từng lượt.";
    if (els.processedPreview.getAttribute("src") !== job.preview_url) {
      els.processedPreview.src = job.preview_url;
    }
  } else {
    stopProcessedPreview();
  }
  if (job.metrics?.frames_processed != null) renderStats(job.metrics);
  if (Array.isArray(job.summary)) renderSummary(job.summary);
  if (job.status === "done" && job.downloads?.summary) {
    els.downloadSummary.href = job.downloads.summary;
    els.downloadSummary.hidden = false;
  }

  const events = Array.isArray(job.events) ? job.events : [];
  els.clips.querySelectorAll("[data-pending]").forEach(node => node.remove());
  for (const event of events) {
    if (event.evidence && !event.clip) {
      const note = document.createElement("p");
      note.dataset.pending = event.id;
      const status = event.provisional ? "Tạm đánh dấu, đang theo dõi"
        : event.evidence === "failed" ? "Lỗi lưu đoạn video" : "Đang ghi đoạn video";
      note.textContent = `#${event.track_id} · ${event.label} · ${status}`;
      els.clips.prepend(note);
      continue;
    }
    if (!event.clip || state.eventKeys.has(event.clip)) continue;
    state.eventKeys.add(event.clip);
    // Kết quả mới chèn lên đầu, kết quả cũ bị đẩy xuống.
    els.clips.prepend(clipCard(event));
  }

  if (job.video?.is_live) {
    const visible = new Set(events.map(event => event.clip).filter(Boolean));
    for (const card of els.clips.querySelectorAll("[data-clip]")) {
      if (!visible.has(card.dataset.clip)) {
        state.eventKeys.delete(card.dataset.clip);
        card.remove();
      }
    }
  }
  const totalViolations = events.length;
  const hasData =
    (job.metrics && Number(job.metrics.frames_processed || 0) > 0) ||
    totalViolations > 0 ||
    (Array.isArray(job.summary) && job.summary.length > 0);
  if (hasData) els.outputEmpty.hidden = true;

  if (events.length) {
    els.clipsEmpty.hidden = true;
  } else if (job.status === "done" || job.status === "cancelled" || job.status === "error") {
    els.clipsEmpty.hidden = false;
  }

  if (job.metrics || events.length || (job.summary && job.summary.length)) {
    els.results.hidden = false;
  }
}

function resetRun() {
  stopPolling();
  stopProcessedPreview();
  state.activeJob = null;
  state.pollErrors = 0;
  state.job = null;
  state.eventKeys = new Set();
  // Giới hạn bộ đệm bằng chứng: chỉ giữ khóa lượt gần đây (tối đa 50)
  if (state.eventKeys.size > 50) {
    const keys = Array.from(state.eventKeys);
    // Xóa một nửa cũ nhất
    const toRemove = keys.slice(0, 25);
    toRemove.forEach(k => state.eventKeys.delete(k));
  }
  state.selectedSource = null;
  els.statusPanel.hidden = false;
  els.outputEmpty.hidden = false;
  els.outputEmpty.textContent = "Chưa có kết quả. Các đoạn được đánh dấu sẽ hiện ở đây.";
  els.stopRun.hidden = true;
  els.stopRun.disabled = false;
  els.stopRun.textContent = "Dừng";
  els.newRun.hidden = true;
  els.downloadSummary.hidden = true;
  els.downloadSummary.href = "#";
  els.clips.replaceChildren();
  const summaryStats = document.getElementById("summary-stats");
  if (summaryStats) summaryStats.innerHTML = "";
  els.summaryBody.replaceChildren();
  els.clipsEmpty.hidden = true;
  els.summaryEmpty.hidden = true;
  // Xóa bộ đệm bằng chứng khi dừng
  state.eventKeys = new Set();
  state.activeJob = null;
  state.pollErrors = 0;
  els.framesOnly.hidden = true;
  els.framesCount.textContent = "0";
  els.progressTrack.value = 0;
  els.progressTrack.textContent = "0%";
  if (els.statusPercent) els.statusPercent.textContent = "0%";
  els.statusEyebrow.textContent = "Sẵn sàng";
  els.statusTitle.textContent = "Chưa có phiên xử lý";
  els.statusMessage.textContent = "Chọn nguồn, căn làn, rồi bấm Xác nhận làn và chạy.";
  clearFormError();
  clearJobError();
  clearLaneError();
  els.form.reset();
  updateFileName();
  if (state.config) {
    els.minFrames.value = String(state.config.min_frames);
    els.maxFrames.value = String(state.config.default_max_frames ?? 0);
  }
  clearLanePreview();
  laneState.kind = null;
  laneState.file = null;
  laneState.url = null;
  laneState.label = "";
  laneState.width = 0;
  laneState.height = 0;
  laneState.corners = null;
  laneState.topT = [];
  laneState.bottomT = [];
  laneState.token += 1;
  els.laneEditor.hidden = true;
  els.lanesPanel.hidden = true;
  laneState.count = LANE_COUNT;
  syncLiveSelection();
  setBusy(false);
}

function lerpPoint(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

function evenTs(count) {
  return Array.from({ length: count + 1 }, (_, index) => index / count);
}

function averagePoint(a, b) {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

function projectT(left, right, point) {
  const dx = right[0] - left[0];
  const dy = right[1] - left[1];
  const length2 = dx * dx + dy * dy;
  if (length2 < 1e-6) return 0.5;
  return ((point[0] - left[0]) * dx + (point[1] - left[1]) * dy) / length2;
}

// Đọc hình học làn mẫu (samples/lanes.json) để vạch chia làn ban đầu khớp
// mặt đường thật thay vì luôn chia đôi 50-50.
function referenceLaneModel() {
  const lanes =
    state.config && Array.isArray(state.config.reference_lanes)
      ? state.config.reference_lanes
      : null;
  if (!lanes || lanes.length !== LANE_COUNT) return null;
  const points = [];
  for (const lane of lanes) {
    if (!lane || !Array.isArray(lane.points)) return null;
    for (const point of lane.points) {
      if (!Array.isArray(point) || point.length !== 2) return null;
      const x = Number(point[0]);
      const y = Number(point[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
      points.push([x, y]);
    }
  }
  if (points.length !== LANE_COUNT * 4) return null;

  const ys = points.map((point) => point[1]);
  const midY = (Math.min(...ys) + Math.max(...ys)) / 2;
  const top = points.filter((point) => point[1] < midY).sort((a, b) => a[0] - b[0]);
  const bottom = points.filter((point) => point[1] >= midY).sort((a, b) => a[0] - b[0]);
  if (top.length !== LANE_COUNT * 2 || bottom.length !== LANE_COUNT * 2) return null;

  const topLeft = top[0];
  const topRight = top[top.length - 1];
  const bottomLeft = bottom[0];
  const bottomRight = bottom[bottom.length - 1];
  if (topRight[0] - topLeft[0] < 1 || bottomRight[0] - bottomLeft[0] < 1) return null;

  const clampT = (t) => Math.max(0.02, Math.min(0.98, t));
  const topDivider = averagePoint(top[1], top[2]);
  const bottomDivider = averagePoint(bottom[1], bottom[2]);
  return {
    corners: { topLeft, topRight, bottomRight, bottomLeft },
    topT: [0, clampT(projectT(topLeft, topRight, topDivider)), 1],
    bottomT: [0, clampT(projectT(bottomLeft, bottomRight, bottomDivider)), 1],
  };
}

function laneRowPoints(row) {
  if (!laneState.corners) return [];
  const left = row === "top" ? laneState.corners.topLeft : laneState.corners.bottomLeft;
  const right = row === "top" ? laneState.corners.topRight : laneState.corners.bottomRight;
  const ts = row === "top" ? laneState.topT : laneState.bottomT;
  return ts.map((t) => lerpPoint(left, right, t));
}

function laneHandleRadius() {
  const canvas = els.laneCanvas;
  const scale = canvas.width > 0 && canvas.clientWidth > 0 ? canvas.width / canvas.clientWidth : 1;
  return Math.max(5, 7 * scale);
}

function renderLanes() {
  const canvas = els.laneCanvas;
  if (!laneState.corners) return;
  const ctx = canvas.getContext("2d");
  const count = laneState.count;
  const top = laneRowPoints("top");
  const bottom = laneRowPoints("bottom");
  const cssWidth = canvas.clientWidth;
  const scale = cssWidth > 0 ? canvas.width / cssWidth : 1;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!laneState.previewActive) {
    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  // Vùng đường: đa giác giữa hai cạnh hình thang.
  ctx.beginPath();
  ctx.moveTo(top[0][0], top[0][1]);
  for (let index = 1; index <= count; index += 1) ctx.lineTo(top[index][0], top[index][1]);
  for (let index = count; index >= 0; index -= 1) ctx.lineTo(bottom[index][0], bottom[index][1]);
  ctx.closePath();
  ctx.fillStyle = "rgba(14, 165, 233, 0.18)";
  ctx.fill();
  ctx.lineWidth = Math.max(2, 2 * scale);
  ctx.strokeStyle = "#0ea5e9";
  ctx.stroke();

  // Vạch chia làn.
  ctx.save();
  ctx.setLineDash([Math.max(6, 8 * scale), Math.max(5, 6 * scale)]);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
  ctx.lineWidth = Math.max(1.5, 1.5 * scale);
  for (let index = 1; index < count; index += 1) {
    ctx.beginPath();
    ctx.moveTo(top[index][0], top[index][1]);
    ctx.lineTo(bottom[index][0], bottom[index][1]);
    ctx.stroke();
  }
  ctx.restore();

  // Nhãn lane_1 (phải nhất), lane_2 (trái nhất).
  const fontSize = Math.max(12, 13 * scale);
  ctx.font = `600 ${fontSize}px "Segoe UI", system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let lane = 1; lane <= count; lane += 1) {
    const leftIndex = count - lane;
    const rightIndex = count - lane + 1;
    const cx = (top[leftIndex][0] + top[rightIndex][0] + bottom[leftIndex][0] + bottom[rightIndex][0]) / 4;
    const cy = (top[leftIndex][1] + top[rightIndex][1] + bottom[leftIndex][1] + bottom[rightIndex][1]) / 4;
    const label = `Làn ${lane}`;
    const width = ctx.measureText(label).width + 10 * scale;
    const height = fontSize + 6 * scale;
    ctx.fillStyle = "rgba(3, 105, 161, 0.9)";
    ctx.fillRect(cx - width / 2, cy - height / 2, width, height);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, cx, cy);
  }

  // Điểm kéo: vuông, viền đậm, tô màu nhấn khi di chuột hoặc đang kéo.
  const radius = laneHandleRadius();
  const handles = els.lanePreview.querySelectorAll(".lane-handle");
  let handleIndex = 0;
  for (const [row, points] of [["top", top], ["bottom", bottom]]) {
    points.forEach((point, index) => {
      const handle = handles[handleIndex++];
      if (handle) {
        handle.style.left = `${100 * point[0] / canvas.width}%`;
        handle.style.top = `${100 * point[1] / canvas.height}%`;
      }
      const hovered = laneState.hover && laneState.hover.row === row && laneState.hover.index === index;
      const dragging = laneState.dragging && laneState.dragging.row === row && laneState.dragging.index === index;
      ctx.fillStyle = hovered || dragging ? "#0ea5e9" : "#ffffff";
      ctx.strokeStyle = "#0369a1";
      ctx.lineWidth = Math.max(1.5, 1.5 * scale);
      ctx.fillRect(point[0] - radius, point[1] - radius, radius * 2, radius * 2);
      ctx.strokeRect(point[0] - radius, point[1] - radius, radius * 2, radius * 2);
    });
  }
}

function canvasPosition(event) {
  const canvas = els.laneCanvas;
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (canvas.width / rect.width),
    y: (event.clientY - rect.top) * (canvas.height / rect.height),
  };
}

function nearestHandle(position) {
  const threshold = laneHandleRadius() * 1.6;
  let best = null;
  for (const row of ["top", "bottom"]) {
    laneRowPoints(row).forEach((point, index) => {
      const distance = Math.hypot(point[0] - position.x, point[1] - position.y);
      if (distance <= threshold && (!best || distance < best.distance)) {
        best = { row, index, distance };
      }
    });
  }
  return best;
}

function moveHandle(drag, position) {
  const canvas = els.laneCanvas;
  const { row, index } = drag;
  const count = laneState.count;
  const keyLeft = row === "top" ? "topLeft" : "bottomLeft";
  const keyRight = row === "top" ? "topRight" : "bottomRight";
  const left = laneState.corners[keyLeft];
  const right = laneState.corners[keyRight];

  const x = Math.max(0, Math.min(canvas.width - 1, position.x));
  const y = Math.max(0, Math.min(canvas.height - 1, position.y));

  if (index === 0) {
    laneState.corners[keyLeft] = [Math.min(x, right[0] - 5), y];
  } else if (index === count) {
    laneState.corners[keyRight] = [Math.max(x, left[0] + 5), y];
  } else {
    const dx = right[0] - left[0];
    const dy = right[1] - left[1];
    const length2 = dx * dx + dy * dy;
    if (length2 < 1e-6) return;
    let t = ((x - left[0]) * dx + (y - left[1]) * dy) / length2;
    t = Math.max(0.02, Math.min(0.98, t));
    const ts = row === "top" ? laneState.topT : laneState.bottomT;
    ts[index] = t;
  }

  laneState.dirty = true;
  renderLanes();
}

function computeLanes() {
  const count = laneState.count;
  const top = laneRowPoints("top");
  const bottom = laneRowPoints("bottom");
  const round = (value) => Math.round(value * 10) / 10;
  const lanes = [];
  for (let lane = 1; lane <= count; lane += 1) {
    const leftIndex = count - lane;
    const rightIndex = leftIndex + 1;
    // Dùng đúng các điểm trên vạch chia đã kéo (topT/bottomT), không chia cứng.
    // lane_1 là làn ngoài cùng bên phải (rightIndex = count).
    const points = [
      top[rightIndex],
      top[leftIndex],
      bottom[leftIndex],
      bottom[rightIndex],
    ].map(([x, y]) => [round(x), round(y)]);
    const name = `lane_${lane}`;
    const allowed = state.config?.reference_lanes?.find(item => item.name === name)?.allowed_classes;
    lanes.push(allowed ? { name, points, allowed_classes: allowed } : { name, points });
  }
  return lanes;
}

function defaultFractions() {
  const values =
    state.config && Array.isArray(state.config.trapezoid_fractions)
      ? state.config.trapezoid_fractions
      : [
          [0.58, 0.15],
          [0.70, 0.15],
          [0.88, 0.96],
          [0.48, 0.96],
        ];
  return values;
}

function resetTrapezoid() {
  if (!laneState.width || !laneState.height) return;
  const reference = referenceLaneModel();
  if (reference) {
    const refSize =
      state.config && Array.isArray(state.config.lane_reference)
        ? state.config.lane_reference
        : [laneState.width, laneState.height];
    const refWidth = Math.max(1, Number(refSize[0]) || laneState.width);
    const refHeight = Math.max(1, Number(refSize[1]) || laneState.height);
    const sx = laneState.width / refWidth;
    const sy = laneState.height / refHeight;
    const scalePoint = ([x, y]) => [
      Math.max(0, Math.min(laneState.width, x * sx)),
      Math.max(0, Math.min(laneState.height, y * sy)),
    ];
    laneState.corners = {
      topLeft: scalePoint(reference.corners.topLeft),
      topRight: scalePoint(reference.corners.topRight),
      bottomRight: scalePoint(reference.corners.bottomRight),
      bottomLeft: scalePoint(reference.corners.bottomLeft),
    };
    laneState.topT = reference.topT.slice();
    laneState.bottomT = reference.bottomT.slice();
  } else {
    const [tl, tr, br, bl] = defaultFractions();
    laneState.corners = {
      topLeft: [tl[0] * laneState.width, tl[1] * laneState.height],
      topRight: [tr[0] * laneState.width, tr[1] * laneState.height],
      bottomRight: [br[0] * laneState.width, br[1] * laneState.height],
      bottomLeft: [bl[0] * laneState.width, bl[1] * laneState.height],
    };
    laneState.topT = evenTs(laneState.count);
    laneState.bottomT = evenTs(laneState.count);
  }
  laneState.dirty = false;
  els.statusMessage.textContent =
    "Đã đặt lại vùng làn. Kéo 4 điểm vuông ở mép đường và 2 điểm trên vạch chia để khớp mặt đường.";
  renderLanes();
}

function clearLanePreview() {
  stopProcessedPreview();
  if (laneState.previewUrl) URL.revokeObjectURL(laneState.previewUrl);
  laneState.previewUrl = null;
  laneState.previewActive = false;
  laneState.showSource = false;
  els.lanePreview.replaceChildren();
  syncPreviewToggle();
  els.lanePlayerNote.hidden = true;
  if (els.laneStage) els.laneStage.style.aspectRatio = "";
}

function createPreviewVideo(src) {
  const video = document.createElement("video");
  video.src = src;
  video.autoplay = true;
  video.muted = true;
  video.loop = true;
  video.playsInline = true;
  video.tabIndex = -1;
  video.setAttribute("aria-hidden", "true");
  return video;
}

function waitVideoMeta(video) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      video.removeEventListener("loadeddata", finish);
      video.removeEventListener("canplay", finish);
      video.removeEventListener("resize", finish);
      video.removeEventListener("error", fail);
    };
    const finish = () => {
      if (settled || video.readyState < 2) return;
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        settled = true;
        cleanup();
        resolve({ width: video.videoWidth, height: video.videoHeight });
      }
    };
    const fail = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error("Không xem trước được video"));
    };
    video.addEventListener("loadeddata", finish);
    video.addEventListener("canplay", finish);
    video.addEventListener("resize", finish);
    video.addEventListener("error", fail, { once: true });
    // Chờ sự kiện loadeddata để lấy đúng kích thước sau khi trình duyệt áp siêu dữ liệu cắt khung hình.
    finish();
  });
}

function youtubeId(url) {
  try {
    const parsed = new URL(url);
    if (parsed.hostname.includes("youtu.be")) return parsed.pathname.slice(1);
    if (parsed.pathname.startsWith("/live/")) return parsed.pathname.split("/")[2] || "";
    return parsed.searchParams.get("v") || "";
  } catch {
    return "";
  }
}

function applyEditorSize(width, height) {
  laneState.width = Math.max(1, Math.round(width));
  laneState.height = Math.max(1, Math.round(height));
  els.laneCanvas.width = laneState.width;
  els.laneCanvas.height = laneState.height;
  els.laneStage.style.aspectRatio = `${laneState.width} / ${laneState.height}`;
  laneState.count = LANE_COUNT;
  resetTrapezoid();
  els.laneEditor.hidden = false;
  els.lanesPanel.hidden = false;
  setBusy(state.busy);
  renderLanes();
}

async function selectSource(source) {
  if (!source) return;
  if (source.kind === "live" && laneState.kind === "live" && source.url === laneState.url) return;
  clearFormError();
  clearLaneError();
  const token = ++laneState.token;
  laneState.loading = true;

  clearLanePreview();
  els.lanesPanel.hidden = false;
  els.laneEditor.hidden = true;
  els.confirmLanes.disabled = true;
  els.resetTrapezoid.disabled = true;

  state.selectedSource = source;
  laneState.kind = source.kind;
  laneState.file = source.file || null;
  laneState.url = source.url || null;
  laneState.label = source.label || "";
  syncLiveSelection();
  updateFileName();

  try {
    if (source.kind === "upload") {
      const url = URL.createObjectURL(source.file);
      laneState.previewUrl = url;
      const video = createPreviewVideo(url);
      els.lanePreview.append(video);
      const dims = await waitVideoMeta(video);
      if (token !== laneState.token) return;
      laneState.previewActive = true;
      applyEditorSize(dims.width, dims.height);
      els.statusMessage.textContent =
        `Video ${dims.width} × ${dims.height} điểm ảnh (chỉ xem trước). ` +
        "Kéo 4 điểm vuông và 2 điểm trên vạch chia để căn đúng mặt đường rồi bấm “Xác nhận làn và chạy”.";
    } else if (source.kind === "sample") {
      const video = createPreviewVideo("/api/sample-video");
      els.lanePreview.append(video);
      let dims = {
        width: (state.config && state.config.lane_reference && state.config.lane_reference[0]) || 640,
        height: (state.config && state.config.lane_reference && state.config.lane_reference[1]) || 360,
      };
      try {
        dims = await waitVideoMeta(video);
      } catch {
        // vẫn cho căn làn theo kích thước chuẩn của video mẫu
      }
      if (token !== laneState.token) return;
      laneState.previewActive = true;
      applyEditorSize(dims.width, dims.height);
      els.statusMessage.textContent =
        `Video mẫu ${dims.width} × ${dims.height} điểm ảnh (chỉ xem trước). ` +
        "Đã căn theo vạch kẻ thật của video mẫu; kéo điểm vuông hoặc 2 điểm trên vạch chia nếu cần rồi bấm “Xác nhận làn và chạy”.";
    } else {
      const videoId = youtubeId(source.url);
      if (videoId) {
        const iframe = document.createElement("iframe");
        iframe.src = `https://www.youtube.com/embed/${videoId}?rel=0&controls=1&autoplay=1&mute=1&playsinline=1`;
        iframe.title = source.label || "Video trực tiếp trên YouTube";
        iframe.allow = "autoplay; encrypted-media; picture-in-picture; fullscreen";
        iframe.referrerPolicy = "strict-origin-when-cross-origin";
        els.lanePreview.append(iframe);
        // Để YouTube nhận thao tác ngoài các điểm kéo, kể cả khi đang phân tích.
        for (let i = 0; i < 2 * (LANE_COUNT + 1); i++) {
          const handle = document.createElement("span");
          handle.className = "lane-handle";
          els.lanePreview.append(handle);
        }
        laneState.previewActive = true;
      } else {
        els.lanePlayerNote.hidden = false;
      }
      applyEditorSize(1280, 720);
      els.statusMessage.textContent =
        "Kéo các điểm vuông để căn làn rồi bấm “Xác nhận làn và chạy”." +
        (videoId ? " Khi bạn tạm dừng video YouTube, phiên phân tích vẫn chạy." : "");
    }
  } catch (error) {
    if (token !== laneState.token) return;
    clearLanePreview();
    els.lanesPanel.hidden = true;
    state.selectedSource = null;
    laneState.kind = null;
    laneState.file = null;
    laneState.url = null;
    laneState.corners = null;
    syncLiveSelection();
    showLaneError(error.message);
    showFormError(error.message);
    setBusy(false);
  } finally {
    if (token === laneState.token) laneState.loading = false;
  }
}

function buildJobRequest() {
  const source = state.selectedSource;
  if (!source || !laneState.corners) {
    showFormError("Chọn nguồn và căn làn trước khi chạy.");
    return null;
  }
  const file = source.kind === "upload" ? source.file : null;
  if (
    file &&
    state.config &&
    file.size > state.config.max_upload_mb * 1024 * 1024
  ) {
    showFormError(`Video vượt quá ${state.config.max_upload_mb} MB.`);
    return null;
  }

  const lanes = computeLanes();
  const data = new FormData();
  data.append("lanes_json", JSON.stringify(lanes));
  data.append("lanes_width", String(laneState.width));
  data.append("lanes_height", String(laneState.height));
  data.append("min_frames", els.minFrames.value || String(state.config?.min_frames ?? 10));

  const unlimited = source.kind === "live" && !source.offline;
  data.append("max_frames", unlimited ? "0" : (els.maxFrames.value.trim() || "0"));
  if (source.kind === "live") {
    data.append("source", source.url);
    return { url: "/api/jobs", options: { method: "POST", body: data } };
  }

  if (source.kind === "sample") {
    return { url: "/api/jobs/sample", options: { method: "POST", body: data } };
  }
  data.append("video", file, file.name);
  return { url: "/api/jobs", options: { method: "POST", body: data } };
}

function confirmRun() {
  if (state.busy || laneState.loading) return;
  clearFormError();
  clearLaneError();
  const request = buildJobRequest();
  if (!request) return;
  startJob(request.url, request.options);
}

els.video.addEventListener("change", () => {
  const file = selectedVideo();
  updateFileName();
  if (!file) return;
  selectSource({
    kind: "upload",
    file,
    url: "",
    label: `${file.name} · ${formatBytes(file.size)}`,
  });
});

els.confirmLanes.addEventListener("click", confirmRun);
els.resetTrapezoid.addEventListener("click", resetTrapezoid);

els.laneStage.addEventListener("pointerdown", (event) => {
  if (!els.processedPreview.hidden) return;
  const hit = nearestHandle(canvasPosition(event));
  if (!hit) return;
  event.preventDefault();
  laneState.dragging = hit;
  els.laneCanvas.setPointerCapture(event.pointerId);
  els.laneCanvas.classList.add("is-dragging");
  renderLanes();
});

els.laneStage.addEventListener("pointermove", (event) => {
  if (!els.processedPreview.hidden) return;
  if (laneState.dragging) {
    if (!event.buttons) return endLaneDrag(event);
    moveHandle(laneState.dragging, canvasPosition(event));
    return;
  }
  const hit = nearestHandle(canvasPosition(event));
  if (hit?.row === laneState.hover?.row && hit?.index === laneState.hover?.index) return;
  laneState.hover = hit;
  renderLanes();
});

function endLaneDrag(event) {
  if (!laneState.dragging) return;
  laneState.dragging = null;
  els.laneCanvas.classList.remove("is-dragging");
  if (event && els.laneCanvas.hasPointerCapture(event.pointerId)) {
    els.laneCanvas.releasePointerCapture(event.pointerId);
  }
  renderLanes();
}

els.laneCanvas.addEventListener("pointerup", endLaneDrag);
els.laneCanvas.addEventListener("pointercancel", endLaneDrag);
els.laneCanvas.addEventListener("lostpointercapture", endLaneDrag);
els.laneStage.addEventListener("pointerout", () => {
  if (!laneState.dragging && laneState.hover) {
    laneState.hover = null;
    renderLanes();
  }
});

els.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    if (!state.busy) els.video.click();
  }
});

for (const name of ["dragenter", "dragover"]) {
  els.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    els.dropzone.classList.add("is-dragging");
  });
}

for (const name of ["dragleave", "dragend", "drop"]) {
  els.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    if (name !== "drop") els.dropzone.classList.remove("is-dragging");
  });
}

els.dropzone.addEventListener("drop", (event) => {
  if (state.busy) return;
  const file = event.dataTransfer && event.dataTransfer.files ? event.dataTransfer.files[0] : null;
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  els.video.files = transfer.files;
  updateFileName();
  els.dropzone.classList.remove("is-dragging");
  selectSource({
    kind: "upload",
    file,
    url: "",
    label: `${file.name} · ${formatBytes(file.size)}`,
  });
});

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  confirmRun();
});

els.sample.addEventListener("click", () => {
  if (state.busy) return;
  els.video.value = "";
  updateFileName();
  selectSource({
    kind: "sample",
    file: null,
    url: state.config?.sample_name || "video mẫu",
    label: "Video mẫu",
  });
});

async function checkLiveStatus(item, badge, li, radio) {
  badge.textContent = "Đang kiểm tra…";
  badge.className = "live-badge checking";
  try {
    const response = await fetch(`/api/live-status?url=${encodeURIComponent(item.url)}`, {
      cache: "no-store",
    });
    const data = await readJson(response);
    if (!response.ok) throw new Error(errorMessage(data));
    if (data.live === true) {
      badge.textContent = "ĐANG PHÁT TRỰC TIẾP";
      badge.className = "live-badge live";
      item.offline = false;
      radio.dataset.selectable = "1";
      li.classList.remove("is-offline");
    } else if (data.live === false) {
      badge.textContent = data.available_recording_url ? "BẢN GHI" : "NGOẠI TUYẾN";
      badge.className = "live-badge offline";
      item.offline = true;
      radio.dataset.selectable = "1";
      li.classList.add("is-offline");
      badge.title = data.available_recording_url
        ? "Chọn để xử lý bản ghi."
        : "Chọn để thử mở video từ liên kết gốc.";
    } else {
      badge.textContent = "CHƯA RÕ TRẠNG THÁI";
      badge.className = "live-badge unknown";
      radio.dataset.selectable = "0";
      li.classList.add("is-offline");
    }
    if (radio.checked && radio.isConnected && radio.dataset.selectable === "1") {
      state.selectedSource.offline = item.offline;
    }
    if (data.error) badge.title = data.error;
  } catch (error) {
    badge.textContent = "LỖI";
    badge.className = "live-badge unknown";
    badge.title = error.message;
    radio.dataset.selectable = "0";
    li.classList.add("is-offline");
  }
  setBusy(state.busy);
}

function selectLiveSource(item) {
  els.video.value = "";
  updateFileName();
  selectSource({
    kind: "live",
    file: null,
    url: item.url,
    label: item.label,
    offline: item.offline === true,
  });
}

function syncLiveSelection() {
  const current =
    state.selectedSource && state.selectedSource.kind === "live"
      ? state.selectedSource.url
      : "";
  for (const radio of document.querySelectorAll('input[name="live-source"]')) {
    radio.checked = radio.value === current;
  }
}

function sourceItem(item) {
  const li = document.createElement("li");
  li.className = "source-card";

  const choice = document.createElement("label");
  choice.className = "source-choice";

  const radio = document.createElement("input");
  radio.type = "radio";
  radio.name = "live-source";
  radio.value = item.url;
  radio.dataset.selectable = "0";
  radio.disabled = true;
  radio.checked =
    state.selectedSource && state.selectedSource.kind === "live" && state.selectedSource.url === item.url;
  radio.addEventListener("change", () => {
    if (radio.checked) selectLiveSource(item);
  });

  const title = document.createElement("span");
  title.className = "source-title";
  title.textContent = item.label;
  title.title = item.label;

  const badge = document.createElement("span");
  badge.className = "live-badge checking";
  badge.textContent = "Đang kiểm tra…";

  choice.append(radio, title, badge);

  const embed = document.createElement("div");
  embed.className = "source-embed";
  const videoId = youtubeId(item.url);
  if (videoId) {
    const iframe = document.createElement("iframe");
    iframe.src = `https://www.youtube.com/embed/${videoId}?rel=0&autoplay=1`;
    iframe.title = item.label;
    iframe.loading = "lazy";
    iframe.tabIndex = -1;
    iframe.allow =
      "accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share";
    iframe.referrerPolicy = "strict-origin-when-cross-origin";
    iframe.allowFullscreen = false;
    embed.append(iframe);
  } else {
    const note = document.createElement("p");
    note.className = "preview-note";
    note.textContent = "Luồng trực tiếp";
    embed.append(note);
  }

  const activate = () => {
    if (radio.disabled) return;
    if (!radio.checked) {
      radio.checked = true;
      selectLiveSource(item);
    }
  };
  choice.addEventListener("click", (event) => {
    if (event.target !== radio) activate();
  });
  embed.addEventListener("click", activate);

  li.append(embed, choice);
  checkLiveStatus(item, badge, li, radio);
  return li;
}

async function loadSources() {
  const list = els.liveSources;
  if (!list) return;
  list.replaceChildren();
  const loading = document.createElement("li");
  loading.className = "source-empty";
  loading.textContent = "Đang tải danh sách camera…";
  list.append(loading);

  try {
    const response = await fetch("/api/sources", { cache: "no-store" });
    const payload = await readJson(response);
    if (!response.ok) throw new Error(errorMessage(payload));
    const sources = payload.sources || [];
    list.replaceChildren();
    if (!sources.length) {
      const empty = document.createElement("li");
      empty.className = "source-empty";
      empty.textContent = "Chưa cấu hình nguồn camera trực tiếp.";
      list.append(empty);
      return;
    }
    for (const item of sources) list.append(sourceItem(item));
    syncLiveSelection();
  } catch (error) {
    list.replaceChildren();
    const failed = document.createElement("li");
    failed.className = "source-empty";
    failed.textContent = `Không tải được danh sách camera: ${error.message}`;
    list.append(failed);
  }
}

els.refreshLive.addEventListener("click", loadSources);

// Bánh xe chuột cuộn ngang danh sách nguồn (khi có nhiều nguồn hơn vùng xem).
els.liveSources.addEventListener(
  "wheel",
  (event) => {
    const list = els.liveSources;
    if (list.scrollWidth <= list.clientWidth) return;
    const horizontal = Math.abs(event.deltaX) > Math.abs(event.deltaY);
    const delta = horizontal ? event.deltaX : event.deltaY;
    if (!delta) return;
    const step =
      event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? list.clientWidth : 1;
    const before = list.scrollLeft;
    list.scrollLeft += delta * step;
    if (list.scrollLeft !== before) event.preventDefault();
  },
  { passive: false },
);
els.stopRun.addEventListener("click", async () => {
  if (!state.activeJob) return;
  els.stopRun.disabled = true;
  els.stopRun.textContent = "Đang dừng…";
  try {
    const response = await fetch(`/api/jobs/${state.activeJob}/cancel`, {
      method: "POST",
    });
    if (response.status === 409) {
      schedulePoll(300);
      return;
    }
    const job = await readJson(response);
    if (!response.ok) throw new Error(errorMessage(job));
    updateStatus(job);
    schedulePoll(500);
  } catch (error) {
    els.stopRun.disabled = false;
    els.stopRun.textContent = "Dừng";
    showJobError(error.message);
  }
});
els.newRun.addEventListener("click", resetRun);

// Đóng trang hoặc rời trang thì dừng phiên xử lý đang chạy.
window.addEventListener("pagehide", () => {
  if (!state.activeJob || !state.busy) return;
  navigator.sendBeacon(`/api/jobs/${state.activeJob}/cancel`);
});

loadConfig();
loadSources();
setBusy(false);

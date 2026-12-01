// okkhi stereo driver: GXIVISION-LS1M02 USB stereo camera over raw V4L2.
//
// Capture: V4L2 ioctl + mmap streaming. MJPEG decode: libjpeg-turbo
// (jpeglib API). No OpenCV in this node (okkhi rule: OpenCV is used only for
// offline calibration).
//
// The module is one UVC device that outputs both sensors side by side in
// one frame (left half = left lens, verified), so both eyes share a stamp.

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>  // jpeglib.h needs FILE declared first
#include <jpeglib.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <ctime>
#include <deque>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "camera_calibration_parsers/parse.hpp"
#include "okkhi/mailbox.hpp"
#include "okkhi/pinhole_model.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace okkhi
{

using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

namespace
{

// Stereo modes the unit advertises: {full width, height} -> max fps per
// fourcc. Checked with v4l2-ctl on the connected unit and the datasheet.
const std::map<std::pair<int, int>, std::map<std::string, int>> kStereoModes = {
  {{2560, 720}, {{"MJPG", 30}, {"YUYV", 5}}},
  {{1280, 480}, {{"MJPG", 30}, {"YUYV", 15}}},
  {{1280, 360}, {{"MJPG", 30}, {"YUYV", 25}}},
};

// Applied in this order: auto modes before the values they gate.
const std::vector<std::pair<std::string, uint32_t>> kControls = {
  {"auto_exposure", V4L2_CID_EXPOSURE_AUTO},
  {"exposure_time_absolute", V4L2_CID_EXPOSURE_ABSOLUTE},
  {"gain", V4L2_CID_GAIN},
  {"brightness", V4L2_CID_BRIGHTNESS},
  {"contrast", V4L2_CID_CONTRAST},
  {"saturation", V4L2_CID_SATURATION},
  {"hue", V4L2_CID_HUE},
  {"gamma", V4L2_CID_GAMMA},
  {"sharpness", V4L2_CID_SHARPNESS},
  {"white_balance_automatic", V4L2_CID_AUTO_WHITE_BALANCE},
  {"white_balance_temperature", V4L2_CID_WHITE_BALANCE_TEMPERATURE},
  {"power_line_frequency", V4L2_CID_POWER_LINE_FREQUENCY},
  {"backlight_compensation", V4L2_CID_BACKLIGHT_COMPENSATION},
};

int xioctl(int fd, unsigned long req, void * arg)  // NOLINT(runtime/int)
{
  int r;
  do {
    r = ioctl(fd, req, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

std::string fourcc_str(uint32_t f)
{
  return std::string{static_cast<char>(f & 0xFF), static_cast<char>((f >> 8) & 0xFF),
    static_cast<char>((f >> 16) & 0xFF), static_cast<char>((f >> 24) & 0xFF)};
}

int64_t mono_ns()
{
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

inline uint8_t clamp8(int v) {return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));}

// libjpeg error handling: default error_exit() calls exit(); jump back.
struct JpegError
{
  jpeg_error_mgr pub;
  jmp_buf jump;
  char msg[JMSG_LENGTH_MAX];
};

void jpeg_error_exit(j_common_ptr cinfo)
{
  auto * err = reinterpret_cast<JpegError *>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, err->msg);
  longjmp(err->jump, 1);
}

void jpeg_silent(j_common_ptr, int) {}

// Maps the camera's UVC source clock (STC, 48 MHz on okkhi) to host
// CLOCK_MONOTONIC. Each frame's first payload header carries the PTS (device
// time when raw frame capture began) and an SCR sample (STC + the USB SOF at
// which it was taken). The metadata node gives the host time and host SOF
// at which that payload arrived, so host_time(STC) = arrival -
// (host SOF - SCR SOF) ms. A least-squares line over a sliding window fits
// rate and offset; the 1 ms SOF quantisation averages out.
class DeviceClock
{
public:
  void reset()
  {
    samples_.clear();
    stc_.reset();
    fit_ok_ = false;
  }

  // Returns false until enough samples are collected for a fit.
  bool add(uint32_t pts, uint32_t stc, uint16_t scr_sof, int64_t arrival_ns, uint16_t host_sof,
    int64_t * pts_host_ns)
  {
    // PTS precedes the SCR sample by about one frame: unwrap it relative to
    // the unwrapped STC so the two never land on different 2^32 epochs.
    const int64_t stc_u = stc_.unwrap(stc);
    const int64_t pts_u = stc_u - static_cast<int64_t>(static_cast<uint32_t>(stc - pts));
    const int sof_delay_ms = ((host_sof & 0x7ff) - (scr_sof & 0x7ff) + 2048) % 2048;
    if (sof_delay_ms > 50) {
      return fit_ok_ && map(pts_u, pts_host_ns);  // implausible SOF pair: skip sample
    }
    samples_.push_back({stc_u, arrival_ns - sof_delay_ms * 1000000LL});
    while (samples_.size() > kWindow) {
      samples_.pop_front();
    }
    fit();
    return fit_ok_ && map(pts_u, pts_host_ns);
  }

  double rate_hz() const {return 1.0 / slope_s_per_tick_;}

private:
  struct Unwrap
  {
    bool init{false};
    uint32_t last{0};
    int64_t high{0};
    void reset() {init = false; high = 0;}
    int64_t unwrap(uint32_t v)
    {
      if (init && v < last && last - v > 0x80000000u) {
        high += (int64_t{1} << 32);
      }
      init = true;
      last = v;
      return high + v;
    }
  };
  struct Sample { int64_t stc; int64_t host_ns; };
  static constexpr size_t kWindow = 300;  // 10 s at 30 fps
  static constexpr size_t kMinSamples = 30;

  void fit()
  {
    fit_ok_ = false;
    if (samples_.size() < kMinSamples) {
      return;
    }
    const auto & o = samples_.front();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const double n = static_cast<double>(samples_.size());
    for (const auto & s : samples_) {
      const double x = static_cast<double>(s.stc - o.stc);
      const double y = static_cast<double>(s.host_ns - o.host_ns) * 1e-9;
      sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const double den = n * sxx - sx * sx;
    if (den <= 0) {
      return;
    }
    const double slope = (n * sxy - sx * sy) / den;
    // Plausible UVC clocks: 1 kHz .. 1 GHz.
    if (!(slope > 1e-9 && slope < 1e-3)) {
      return;
    }
    slope_s_per_tick_ = slope;
    origin_stc_ = o.stc;
    origin_ns_ = o.host_ns;
    intercept_s_ = (sy - slope * sx) / n;
    fit_ok_ = true;
  }

  bool map(int64_t stc_u, int64_t * host_ns) const
  {
    const double x = static_cast<double>(stc_u - origin_stc_);
    *host_ns = origin_ns_ + static_cast<int64_t>((intercept_s_ + slope_s_per_tick_ * x) * 1e9);
    return true;
  }

  std::deque<Sample> samples_;
  Unwrap stc_;
  bool fit_ok_{false};
  double slope_s_per_tick_{1.0 / 48e6}, intercept_s_{0};
  int64_t origin_stc_{0}, origin_ns_{0};
};

}  // namespace

class StereoNode : public rclcpp::Node
{
public:
  StereoNode()
  : Node("okkhi_stereo")
  {
    device_ = declare_parameter("device", "/dev/v4l/by-id/usb-VNV_USB_Camera-video-index0");
    width_ = declare_parameter("width", 2560);
    height_ = declare_parameter("height", 720);
    fps_ = declare_parameter("fps", 30);
    fourcc_ = declare_parameter("fourcc", "MJPG");
    const auto left_frame = declare_parameter("left_frame_id", "okkhi_left_optical_frame");
    const auto right_frame = declare_parameter("right_frame_id", "okkhi_right_optical_frame");
    const auto left_url = declare_parameter("left_camera_info_url", "");
    const auto right_url = declare_parameter("right_camera_info_url", "");
    reopen_delay_ = declare_parameter("reopen_delay_s", 1.0);
    num_buffers_ = declare_parameter("num_buffers", 4);
    // UVC metadata node: per-frame PTS/SCR for device-clock stamps. Empty
    // disables it (stamps fall back to the V4L2 buffer time = USB arrival of
    // the frame's first packet, about 35 ms after frame start on okkhi).
    meta_device_ = declare_parameter(
      "metadata_device", "/dev/v4l/by-id/usb-VNV_USB_Camera-video-index1");
    // Added to every stamp. Residual from UVC PTS (frame start on the device
    // clock) to the instant you want the stamp to mean, e.g. mid-exposure.
    // Unmeasured on okkhi: needs an external reference (LED or IMU).
    stamp_offset_ns_ = static_cast<int64_t>(declare_parameter("stamp_offset_s", 0.0) * 1e9);
    // v4l2 controls: a control is applied only if the parameter is set.
    // (No sentinel value: brightness and hue are valid when negative.)
    for (const auto & c : kControls) {
      declare_parameter(c.first, rclcpp::PARAMETER_INTEGER);
    }

    auto mode = kStereoModes.find({width_, height_});
    if (mode == kStereoModes.end()) {
      throw std::runtime_error(
              "not a stereo mode: " + std::to_string(width_) + "x" +
              std::to_string(height_) + " (valid: 2560x720, 1280x480, 1280x360)");
    }
    auto fmt = mode->second.find(fourcc_);
    if (fmt == mode->second.end()) {
      throw std::runtime_error("fourcc must be MJPG or YUYV");
    }
    if (fps_ > fmt->second) {
      throw std::runtime_error(
              fourcc_ + " " + std::to_string(width_) + "x" + std::to_string(height_) +
              " supports at most " + std::to_string(fmt->second) + " fps");
    }
    eye_w_ = width_ / 2;

    left_info_ = load_info(left_url, left_frame);
    right_info_ = load_info(right_url, right_frame);

    // Plain rclcpp publishers (not image_transport: its compressed plugin
    // would pull OpenCV into the runtime). Default reliable QoS.
    pub_l_ = create_publisher<Image>("left/image_raw", rclcpp::QoS(5));
    pub_r_ = create_publisher<Image>("right/image_raw", rclcpp::QoS(5));
    pub_li_ = create_publisher<CameraInfo>("left/camera_info", rclcpp::QoS(5));
    pub_ri_ = create_publisher<CameraInfo>("right/camera_info", rclcpp::QoS(5));
    pub_l_rect_ = create_publisher<Image>("left/image_rect", rclcpp::QoS(5));
    pub_r_rect_ = create_publisher<Image>("right/image_rect", rclcpp::QoS(5));
    model_l_ = make_model(left_info_);
    model_r_ = make_model(right_info_);
    if (model_l_ && model_r_) {
      RCLCPP_INFO(
        get_logger(), "pinhole model: %s, baseline from right P %.2f mm",
        left_info_.distortion_model.c_str(), model_r_->baseline() * 1e3);
    }

    jerr_.pub.error_exit = jpeg_error_exit;
    jpeg_.err = jpeg_std_error(&jerr_.pub);
    jerr_.pub.error_exit = jpeg_error_exit;
    jerr_.pub.emit_message = jpeg_silent;  // corrupt-data warnings are per frame
    jpeg_create_decompress(&jpeg_);

    running_ = true;
    worker_ = std::thread([this] {worker_loop();});
    thread_ = std::thread([this] {capture_loop();});
  }

  ~StereoNode() override
  {
    running_ = false;
    mailbox_.stop();
    if (thread_.joinable()) {
      thread_.join();
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    close_device();
    jpeg_destroy_decompress(&jpeg_);
  }

private:
  struct Buffer
  {
    void * start{nullptr};
    size_t length{0};
  };

  std::unique_ptr<PinholeModel> make_model(const CameraInfo & info)
  {
    try {
      return std::make_unique<PinholeModel>(info);
    } catch (const std::invalid_argument & e) {
      RCLCPP_WARN(
        get_logger(), "%s: no rectified image (%s)", info.header.frame_id.c_str(), e.what());
      return nullptr;
    }
  }

  CameraInfo load_info(std::string url, const std::string & frame_id)
  {
    CameraInfo info;
    info.header.frame_id = frame_id;
    info.width = eye_w_;
    info.height = height_;
    if (url.empty()) {
      RCLCPP_WARN(
        get_logger(), "No calibration for %s: publishing uncalibrated CameraInfo (K/P zero). "
        "Rectified topics are disabled.", frame_id.c_str());
      return info;
    }
    if (url.rfind("file://", 0) == 0) {
      url = url.substr(7);
    } else if (url.rfind("package://", 0) == 0) {
      // package://<pkg>/<path inside the package share directory>
      const auto rest = url.substr(10);
      const auto slash = rest.find('/');
      try {
        url = ament_index_cpp::get_package_share_directory(rest.substr(0, slash)) +
          (slash == std::string::npos ? "" : rest.substr(slash));
      } catch (const std::exception & e) {
        RCLCPP_WARN(get_logger(), "Cannot resolve %s: %s", url.c_str(), e.what());
        return info;
      }
    }
    if (!url.empty() && url[0] == '~') {
      const char * home = std::getenv("HOME");
      url = std::string(home ? home : "") + url.substr(1);
    }
    if (access(url.c_str(), R_OK) != 0) {
      RCLCPP_WARN(
        get_logger(), "Calibration file not found: %s. Publishing uncalibrated CameraInfo.",
        url.c_str());
      return info;
    }
    std::string name;
    CameraInfo loaded;
    if (!camera_calibration_parsers::readCalibration(url, name, loaded)) {
      throw std::runtime_error("cannot parse calibration " + url);
    }
    if (static_cast<int>(loaded.width) != eye_w_ || static_cast<int>(loaded.height) != height_) {
      throw std::runtime_error(
              url + " is for " + std::to_string(loaded.width) + "x" +
              std::to_string(loaded.height) + " but the stream is " + std::to_string(eye_w_) +
              "x" + std::to_string(height_) +
              " per eye. Each resolution has a different field of view; calibrate this mode.");
    }
    loaded.header.frame_id = frame_id;
    RCLCPP_INFO(get_logger(), "Loaded calibration %s", url.c_str());
    return loaded;
  }

  // ------------------------------------------------------------- V4L2 io
  void open_device()
  {
    fd_ = open(device_.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) {
      throw std::runtime_error("cannot open " + device_ + ": " + strerror(errno));
    }
    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) < 0) {
      throw std::runtime_error("VIDIOC_QUERYCAP failed");
    }
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps :
      cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
      throw std::runtime_error(device_ + " is not a streaming capture node");
    }

    const uint32_t pixfmt = fourcc_ == "MJPG" ? V4L2_PIX_FMT_MJPEG : V4L2_PIX_FMT_YUYV;
    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    f.fmt.pix.width = width_;
    f.fmt.pix.height = height_;
    f.fmt.pix.pixelformat = pixfmt;
    f.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &f) < 0) {
      throw std::runtime_error(std::string("VIDIOC_S_FMT failed: ") + strerror(errno));
    }
    if (static_cast<int>(f.fmt.pix.width) != width_ ||
      static_cast<int>(f.fmt.pix.height) != height_ || f.fmt.pix.pixelformat != pixfmt)
    {
      throw std::runtime_error(
              "device negotiated " + fourcc_str(f.fmt.pix.pixelformat) + " " +
              std::to_string(f.fmt.pix.width) + "x" + std::to_string(f.fmt.pix.height) +
              ", asked " + fourcc_);
    }
    bytesperline_ = f.fmt.pix.bytesperline;

    v4l2_streamparm p{};
    p.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    p.parm.capture.timeperframe.numerator = 1;
    p.parm.capture.timeperframe.denominator = fps_;
    if (xioctl(fd_, VIDIOC_S_PARM, &p) < 0) {
      throw std::runtime_error("VIDIOC_S_PARM failed");
    }
    const auto & tpf = p.parm.capture.timeperframe;
    if (tpf.numerator == 0 || tpf.denominator / tpf.numerator != static_cast<uint32_t>(fps_)) {
      throw std::runtime_error(
              "device negotiated " + std::to_string(tpf.denominator) + "/" +
              std::to_string(tpf.numerator) + " fps, asked " + std::to_string(fps_));
    }

    apply_controls();
    // uvcvideo refuses a metadata format change (EBUSY) once video buffers
    // exist, so set up metadata first; it is streamed before video STREAMON.
    open_meta();

    v4l2_requestbuffers req{};
    req.count = num_buffers_;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
      throw std::runtime_error("VIDIOC_REQBUFS failed");
    }
    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (xioctl(fd_, VIDIOC_QUERYBUF, &b) < 0) {
        throw std::runtime_error("VIDIOC_QUERYBUF failed");
      }
      buffers_[i].length = b.length;
      buffers_[i].start = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_,
          b.m.offset);
      if (buffers_[i].start == MAP_FAILED) {
        buffers_[i].start = nullptr;
        throw std::runtime_error("mmap failed");
      }
      if (xioctl(fd_, VIDIOC_QBUF, &b) < 0) {
        throw std::runtime_error("VIDIOC_QBUF failed");
      }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
      throw std::runtime_error("VIDIOC_STREAMON failed");
    }
    streaming_ = true;
    log_controls();
    RCLCPP_INFO(
      get_logger(), "Opened %s %s %dx%d@%d (%u mmap buffers, raw V4L2)", device_.c_str(),
      fourcc_.c_str(), width_, height_, fps_, req.count);
  }

  // Optional: a failure here only disables device-clock stamps.
  void open_meta()
  {
    clock_.reset();
    warmup_frames_ = 0;
    fit_seen_ = false;
    delay_ns_.clear();
    meta_.clear();
    if (meta_device_.empty()) {
      return;
    }
    mfd_ = open(meta_device_.c_str(), O_RDWR | O_NONBLOCK);
    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_META_CAPTURE;
    f.fmt.meta.dataformat = V4L2_META_FMT_UVC;
    v4l2_requestbuffers req{};
    req.count = 8;
    req.type = V4L2_BUF_TYPE_META_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (mfd_ < 0 || xioctl(mfd_, VIDIOC_S_FMT, &f) < 0 ||
      f.fmt.meta.dataformat != V4L2_META_FMT_UVC || xioctl(mfd_, VIDIOC_REQBUFS, &req) < 0)
    {
      RCLCPP_WARN(
        get_logger(), "UVC metadata %s unavailable (%s): stamps use USB arrival time",
        meta_device_.c_str(), strerror(errno));
      close_meta();
      return;
    }
    meta_bufs_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_META_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (xioctl(mfd_, VIDIOC_QUERYBUF, &b) < 0) {
        close_meta();
        return;
      }
      meta_bufs_[i].length = b.length;
      void * m = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, mfd_, b.m.offset);
      if (m == MAP_FAILED || xioctl(mfd_, VIDIOC_QBUF, &b) < 0) {
        if (m != MAP_FAILED) {
          munmap(m, b.length);
        }
        close_meta();
        return;
      }
      meta_bufs_[i].start = m;
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_META_CAPTURE;
    if (xioctl(mfd_, VIDIOC_STREAMON, &type) < 0) {
      close_meta();
      return;
    }
    meta_streaming_ = true;
  }

  void close_meta()
  {
    if (mfd_ < 0) {
      return;
    }
    if (meta_streaming_) {
      v4l2_buf_type type = V4L2_BUF_TYPE_META_CAPTURE;
      xioctl(mfd_, VIDIOC_STREAMOFF, &type);
      meta_streaming_ = false;
    }
    for (auto & b : meta_bufs_) {
      if (b.start) {
        munmap(b.start, b.length);
      }
    }
    meta_bufs_.clear();
    v4l2_requestbuffers req{};
    req.type = V4L2_BUF_TYPE_META_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    xioctl(mfd_, VIDIOC_REQBUFS, &req);
    close(mfd_);
    mfd_ = -1;
  }

  // Dequeue all ready metadata buffers. Each holds the UVC payload headers
  // of one frame; the first header carries the PTS and an SCR sample.
  // Layout per header: u64 ns, u16 sof, u8 length, u8 flags, then the
  // header bytes after length/flags (PTS 4 B if flags & 0x04, SCR 6 B if
  // flags & 0x08).
  void drain_meta()
  {
    while (mfd_ >= 0) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_META_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      if (xioctl(mfd_, VIDIOC_DQBUF, &b) < 0) {
        return;  // EAGAIN: nothing ready
      }
      const auto * d = static_cast<const uint8_t *>(meta_bufs_[b.index].start);
      if (b.bytesused >= 22 && (d[11] & 0x0c) == 0x0c) {
        MetaRec r{};
        std::memcpy(&r.ns, d, 8);
        std::memcpy(&r.sof, d + 8, 2);
        std::memcpy(&r.pts, d + 12, 4);
        std::memcpy(&r.stc, d + 16, 4);
        std::memcpy(&r.scr_sof, d + 20, 2);
        meta_.push_back(r);
        while (meta_.size() > 16) {
          meta_.pop_front();
        }
      }
      xioctl(mfd_, VIDIOC_QBUF, &b);
    }
  }

  // Device-clock stamp (host monotonic ns) for the frame whose first packet
  // arrived at buf_ns, or -1 if no matching metadata or no clock fit yet.
  int64_t device_stamp(int64_t buf_ns)
  {
    drain_meta();
    for (auto it = meta_.begin(); it != meta_.end(); ++it) {
      if (std::llabs(static_cast<long long>(it->ns) - buf_ns) < 1000000LL) {  // NOLINT
        int64_t t = -1;
        const bool ok = clock_.add(it->pts, it->stc, it->scr_sof, it->ns, it->sof, &t);
        meta_.erase(meta_.begin(), it + 1);
        return ok ? t : -1;
      }
    }
    return -1;
  }

  void close_device()
  {
    close_meta();
    if (fd_ < 0) {
      return;
    }
    if (streaming_) {
      v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      xioctl(fd_, VIDIOC_STREAMOFF, &type);
      streaming_ = false;
    }
    for (auto & b : buffers_) {
      if (b.start) {
        munmap(b.start, b.length);
      }
    }
    buffers_.clear();
    v4l2_requestbuffers req{};
    req.count = 0;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    xioctl(fd_, VIDIOC_REQBUFS, &req);
    close(fd_);
    fd_ = -1;
  }

  void apply_controls()
  {
    for (const auto & c : kControls) {
      int64_t value;
      try {
        rclcpp::Parameter p;
        if (!get_parameter(c.first, p) || p.get_type() != rclcpp::PARAMETER_INTEGER) {
          continue;  // not set: leave the device value unchanged
        }
        value = p.as_int();
      } catch (const rclcpp::exceptions::ParameterUninitializedException &) {
        continue;
      }
      v4l2_control ctrl{};
      ctrl.id = c.second;
      ctrl.value = static_cast<int32_t>(value);
      if (xioctl(fd_, VIDIOC_S_CTRL, &ctrl) < 0) {
        RCLCPP_WARN(
          get_logger(), "set %s=%ld failed: %s", c.first.c_str(), value, strerror(errno));
      }
    }
  }

  void log_controls()
  {
    std::string s;
    for (const auto & c : kControls) {
      v4l2_control ctrl{};
      ctrl.id = c.second;
      if (xioctl(fd_, VIDIOC_G_CTRL, &ctrl) == 0) {
        s += c.first + "=" + std::to_string(ctrl.value) + " ";
      }
    }
    RCLCPP_INFO(get_logger(), "controls: %s", s.c_str());
  }

  // ----------------------------------------------------------- decoding
  bool decode_mjpeg(const uint8_t * data, size_t size, Image & l, Image & r)
  {
    if (setjmp(jerr_.jump)) {
      jpeg_abort_decompress(&jpeg_);
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "bad JPEG frame: %s", jerr_.msg);
      return false;
    }
    jpeg_mem_src(&jpeg_, data, size);
    jpeg_read_header(&jpeg_, TRUE);
    jpeg_.out_color_space = JCS_EXT_BGR;
    jpeg_start_decompress(&jpeg_);
    if (static_cast<int>(jpeg_.output_width) != width_ ||
      static_cast<int>(jpeg_.output_height) != height_)
    {
      jpeg_abort_decompress(&jpeg_);
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "JPEG is %ux%u, expected %dx%d",
        jpeg_.output_width, jpeg_.output_height, width_, height_);
      return false;
    }
    row_.resize(static_cast<size_t>(width_) * 3);
    const size_t half = static_cast<size_t>(eye_w_) * 3;
    while (jpeg_.output_scanline < jpeg_.output_height) {
      const size_t y = jpeg_.output_scanline;
      JSAMPROW rows[1] = {row_.data()};
      jpeg_read_scanlines(&jpeg_, rows, 1);
      std::memcpy(&l.data[y * half], row_.data(), half);
      std::memcpy(&r.data[y * half], row_.data() + half, half);
    }
    jpeg_finish_decompress(&jpeg_);
    return true;
  }

  void decode_yuyv(const uint8_t * data, Image & l, Image & r)
  {
    // BT.601 FULL range (JFIF), matching the MJPEG path. The uvcvideo
    // driver reports YUYV as limited range, but this unit's Y reaches 0
    // (p1 = 0) and its mean matches MJPEG luma, so it is full range.
    // Width is even, so the split at eye_w_ never cuts a Y0 U Y1 V group.
    for (int y = 0; y < height_; ++y) {
      const uint8_t * src = data + static_cast<size_t>(y) * bytesperline_;
      for (int x = 0; x < width_; x += 2) {
        const int u = src[1] - 128, v = src[3] - 128;
        const int rv = 359 * v + 128, gv = -88 * u - 183 * v + 128, bv = 454 * u + 128;
        for (int k = 0; k < 2; ++k) {
          const int c = 256 * src[2 * k];
          const int px = x + k;
          Image & dst = px < eye_w_ ? l : r;
          uint8_t * o = &dst.data[(static_cast<size_t>(y) * eye_w_ + (px % eye_w_)) * 3];
          o[0] = clamp8((c + bv) >> 8);
          o[1] = clamp8((c + gv) >> 8);
          o[2] = clamp8((c + rv) >> 8);
        }
        src += 4;
      }
    }
  }

  std::unique_ptr<Image> make_image(const std_msgs::msg::Header & h)
  {
    auto m = std::make_unique<Image>();
    m->header = h;
    m->height = height_;
    m->width = eye_w_;
    m->encoding = "bgr8";
    m->is_bigendian = 0;
    m->step = eye_w_ * 3;
    m->data.resize(static_cast<size_t>(m->step) * height_);
    return m;
  }

  // --------------------------------------------------------------- loop
  // Mailbox pipeline. The capture thread only dequeues, stamps (it must see
  // every frame: the device-clock fit needs every SCR sample), copies the
  // bitstream into a one-slot mailbox and requeues the V4L2 buffer at once.
  // The worker decodes, rectifies and publishes the NEWEST frame; a frame
  // that is still unprocessed when the next one arrives is discarded.
  struct Frame
  {
    std::vector<uint8_t> data;
    size_t bytes{0};
    rclcpp::Time stamp;
  };

  void capture_loop()
  {
    auto t_rate = std::chrono::steady_clock::now();
    Frame spare;
    while (running_ && rclcpp::ok()) {
      if (fd_ < 0) {
        try {
          open_device();
        } catch (const std::exception & e) {
          RCLCPP_ERROR_THROTTLE(
            get_logger(), *get_clock(), 5000, "%s; retrying in %.1fs", e.what(), reopen_delay_);
          close_device();
          std::this_thread::sleep_for(std::chrono::duration<double>(reopen_delay_));
          continue;
        }
        t_rate = std::chrono::steady_clock::now();  // rate window starts at open
        reset_counters();
      }
      pollfd pfd{fd_, POLLIN, 0};
      const int pr = poll(&pfd, 1, 1000);
      if (pr < 0 && errno == EINTR) {
        continue;
      }
      if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP))) {
        RCLCPP_ERROR(get_logger(), "no frame within 1 s (poll=%d); reopening device", pr);
        close_device();
        std::this_thread::sleep_for(std::chrono::duration<double>(reopen_delay_));
        continue;
      }
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      if (xioctl(fd_, VIDIOC_DQBUF, &b) < 0) {
        if (errno == EAGAIN) {
          continue;
        }
        RCLCPP_ERROR(get_logger(), "VIDIOC_DQBUF: %s; reopening device", strerror(errno));
        close_device();
        std::this_thread::sleep_for(std::chrono::duration<double>(reopen_delay_));
        continue;
      }

      // Stamp, best source first:
      //  1. device PTS (frame start on the camera clock) mapped to host time
      //     via SCR: removes the ~35 ms bridge/USB delay and USB jitter;
      //  2. V4L2 buffer time = host arrival of the frame's first packet;
      //  3. now() at dequeue.
      // All are host CLOCK_MONOTONIC, shifted to ROS time, plus
      // stamp_offset_s.
      const auto now = this->now();
      const int64_t now_mono = mono_ns();
      int64_t t_ns = now_mono;
      StampSrc src = StampSrc::kDequeue;
      bool hold = false;
      if ((b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
        const int64_t buf_ns = static_cast<int64_t>(b.timestamp.tv_sec) * 1000000000LL +
          static_cast<int64_t>(b.timestamp.tv_usec) * 1000LL;
        t_ns = buf_ns;
        src = StampSrc::kBuffer;
        const int64_t dev_ns = device_stamp(buf_ns);
        if (dev_ns > 0) {
          t_ns = dev_ns;
          src = StampSrc::kDevice;
          fit_seen_ = true;
          delay_ns_.push_back(buf_ns - dev_ns);
          while (delay_ns_.size() > 300) {
            delay_ns_.pop_front();
          }
        } else if (fit_seen_ && !delay_ns_.empty()) {
          // Fit is running but this frame's metadata is missing: estimate
          // frame start from USB arrival minus the median measured delay
          // (~36 ms on okkhi), so stamps never jump between sources.
          std::vector<int64_t> d(delay_ns_.begin(), delay_ns_.end());
          std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
          t_ns = buf_ns - d[d.size() / 2];
          src = StampSrc::kDevice;
          ++n_meta_miss_;
        } else if (mfd_ >= 0 && ++warmup_frames_ <= kWarmupFrames) {
          // Before the FIRST clock fit only: publishing USB-arrival stamps
          // would make stamps jump back ~36 ms when the fit lands. Hold.
          hold = true;
          ++n_held_;
        }
      }
      if (!hold && src != stamp_src_) {
        static const char * names[] = {
          "now() at dequeue", "V4L2 buffer time (USB arrival of first packet)",
          "device PTS via UVC SCR clock fit (frame start)"};
        if (src == StampSrc::kDevice) {
          RCLCPP_INFO(
            get_logger(), "stamp source: %s, device clock %.6f MHz",
            names[static_cast<int>(src)], clock_.rate_hz() * 1e-6);
        } else {
          RCLCPP_INFO(get_logger(), "stamp source: %s", names[static_cast<int>(src)]);
        }
        stamp_src_ = src;
      }

      const bool bad = b.flags & V4L2_BUF_FLAG_ERROR;
      if (!hold && !bad) {
        spare.stamp =
          now - rclcpp::Duration::from_nanoseconds(now_mono - t_ns - stamp_offset_ns_);
        spare.bytes = b.bytesused;
        if (spare.data.size() < spare.bytes) {
          spare.data.resize(spare.bytes);
        }
        std::memcpy(spare.data.data(), buffers_[b.index].start, spare.bytes);
      }
      if (xioctl(fd_, VIDIOC_QBUF, &b) < 0) {
        RCLCPP_ERROR(get_logger(), "VIDIOC_QBUF: %s; reopening device", strerror(errno));
        close_device();
        continue;
      }
      if (bad) {
        ++n_bad_;
      } else if (!hold) {
        ++n_captured_;
        mailbox_.put(spare);  // spare now holds the discarded frame or an empty one
      }

      const auto tn = std::chrono::steady_clock::now();
      const double dt = std::chrono::duration<double>(tn - t_rate).count();
      if (dt >= 10.0) {
        const uint64_t dropped = mailbox_.dropped();
        RCLCPP_INFO(
          get_logger(),
          "publish rate %.1f Hz | captured %lu, published %lu, stale dropped %lu, bad %lu, "
          "held (clock warm-up) %lu, metadata misses (stamp estimated) %lu | "
          "worker %.1f ms/frame (max %.1f)",
          n_published_ / dt, static_cast<unsigned long>(n_captured_.load()),  // NOLINT
          static_cast<unsigned long>(n_published_.load()),  // NOLINT
          static_cast<unsigned long>(dropped - dropped_at_reset_),  // NOLINT
          static_cast<unsigned long>(n_bad_.load()),  // NOLINT
          static_cast<unsigned long>(n_held_.load()),  // NOLINT
          static_cast<unsigned long>(n_meta_miss_.load()),  // NOLINT
          n_published_ ? work_ms_sum_ / n_published_ : 0.0, work_ms_max_.load());
        reset_counters();
        t_rate = tn;
      }
    }
  }

  void reset_counters()
  {
    n_captured_ = n_published_ = n_bad_ = n_held_ = n_meta_miss_ = 0;
    work_ms_sum_ = work_ms_max_ = 0.0;
    dropped_at_reset_ = mailbox_.dropped();
  }

  void worker_loop()
  {
    Frame f;
    while (running_) {
      if (!mailbox_.take(f)) {
        return;  // stopped
      }
      const auto t0 = std::chrono::steady_clock::now();
      std_msgs::msg::Header h;
      h.stamp = f.stamp;
      h.frame_id = left_info_.header.frame_id;
      auto l = make_image(h);
      h.frame_id = right_info_.header.frame_id;
      auto r = make_image(h);
      bool ok;
      if (fourcc_ == "MJPG") {
        ok = decode_mjpeg(f.data.data(), f.bytes, *l, *r);
      } else {
        ok = f.bytes >= static_cast<size_t>(bytesperline_) * height_;
        if (ok) {
          decode_yuyv(f.data.data(), *l, *r);
        }
      }
      if (!ok) {
        ++n_bad_;
        continue;
      }
      // Raw first (const-ref publish: no copy without intra-process), so
      // rectification never delays the raw topics; then rectified.
      auto li = std::make_unique<CameraInfo>(left_info_);
      auto ri = std::make_unique<CameraInfo>(right_info_);
      li->header.stamp = f.stamp;
      ri->header.stamp = f.stamp;
      pub_l_->publish(*l);
      pub_r_->publish(*r);
      pub_li_->publish(std::move(li));
      pub_ri_->publish(std::move(ri));
      publish_rect(*l, model_l_.get(), pub_l_rect_);
      publish_rect(*r, model_r_.get(), pub_r_rect_);
      const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      ++n_published_;
      work_ms_sum_ = work_ms_sum_ + ms;
      if (ms > work_ms_max_) {
        work_ms_max_ = ms;
      }
    }
  }

  // Rectified image through the in-house pinhole model; only computed when
  // someone subscribes and the eye is calibrated.
  void publish_rect(
    const Image & raw, const PinholeModel * model,
    const rclcpp::Publisher<Image>::SharedPtr & pub)
  {
    if (!model || pub->get_subscription_count() == 0) {
      return;
    }
    auto out = make_image(raw.header);
    model->rectifyImage(raw.data.data(), out->data.data());
    pub->publish(std::move(out));
  }

  enum class StampSrc { kDequeue = 0, kBuffer = 1, kDevice = 2, kNone = 3 };
  struct MetaRec
  {
    uint64_t ns;
    uint16_t sof;
    uint32_t pts, stc;
    uint16_t scr_sof;
  };

  // params
  std::string device_, fourcc_, meta_device_;
  int64_t stamp_offset_ns_{0};
  int width_{0}, height_{0}, fps_{0}, eye_w_{0}, num_buffers_{4};
  double reopen_delay_{1.0};
  CameraInfo left_info_, right_info_;

  // v4l2
  int fd_{-1};
  bool streaming_{false};
  StampSrc stamp_src_{StampSrc::kNone};

  // UVC metadata + device clock
  int mfd_{-1};
  bool meta_streaming_{false};
  std::vector<Buffer> meta_bufs_;
  std::deque<MetaRec> meta_;
  DeviceClock clock_;
  int warmup_frames_{0};
  bool fit_seen_{false};
  std::deque<int64_t> delay_ns_;  // buf_ns - dev_ns, last 10 s
  std::atomic<uint64_t> n_meta_miss_{0}, n_held_{0};
  static constexpr int kWarmupFrames = 90;  // 3 s; then fall back to buffer time
  int bytesperline_{0};
  std::vector<Buffer> buffers_;

  // jpeg
  jpeg_decompress_struct jpeg_{};
  JpegError jerr_{};
  std::vector<uint8_t> row_;

  rclcpp::Publisher<Image>::SharedPtr pub_l_, pub_r_;
  rclcpp::Publisher<CameraInfo>::SharedPtr pub_li_, pub_ri_;
  rclcpp::Publisher<Image>::SharedPtr pub_l_rect_, pub_r_rect_;
  std::unique_ptr<PinholeModel> model_l_, model_r_;

  // mailbox pipeline
  Mailbox<Frame> mailbox_;
  std::atomic<uint64_t> n_captured_{0}, n_published_{0}, n_bad_{0};
  std::atomic<double> work_ms_sum_{0.0}, work_ms_max_{0.0};
  uint64_t dropped_at_reset_{0};

  std::atomic<bool> running_{false};
  std::thread thread_, worker_;
};

}  // namespace okkhi

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int rc = 0;
  try {
    rclcpp::spin(std::make_shared<okkhi::StereoNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("okkhi_stereo"), "%s", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}

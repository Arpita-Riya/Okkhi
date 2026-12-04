// okkhi stereo driver: ROS 2 wrapper around okkhi-sdk. Capture, device-clock stamps, decode, rectification
// and GPU depth live in the SDK; this node maps parameters, publishes topics
// and logs rates. No OpenCV.
//
// Threads: the grab thread grabs (decode + subscribed rectification) and
// publishes raw/rect; it hands the decoded eyes to the depth thread through a
// newest-wins mailbox, so depth never slows the raw topics.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "okkhi_sdk/camera.hpp"
#include "okkhi_sdk/depth_engine.hpp"
#include "okkhi_sdk/mailbox.hpp"
#include "okkhi_sdk/pinhole_model.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/point_field.hpp"
#include "stereo_msgs/msg/disparity_image.hpp"

namespace okkhi
{

using sensor_msgs::msg::CameraInfo;
using RosImage = sensor_msgs::msg::Image;

class StereoNode : public rclcpp::Node
{
public:
  StereoNode()
  : Node("okkhi_stereo")
  {
    InitParams & ip = ip_;
    ip.device = declare_parameter("device", ip.device);
    ip.width = declare_parameter("width", 2560);
    ip.height = declare_parameter("height", 720);
    ip.fps = declare_parameter("fps", 30);
    ip.fourcc = declare_parameter("fourcc", "MJPG");
    left_frame_ = declare_parameter("left_frame_id", "okkhi_left_optical_frame");
    right_frame_ = declare_parameter("right_frame_id", "okkhi_right_optical_frame");
    const auto left_url = declare_parameter("left_camera_info_url", "");
    const auto right_url = declare_parameter("right_camera_info_url", "");
    ip.reopen_delay_s = declare_parameter("reopen_delay_s", 1.0);
    ip.num_buffers = declare_parameter("num_buffers", 4);
    // UVC metadata node: per-frame PTS/SCR for device-clock stamps. Empty
    // disables it (stamps fall back to USB arrival, ~35 ms after frame start).
    ip.metadata_device = declare_parameter("metadata_device", ip.metadata_device);
    // Added to every stamp. Residual from UVC PTS (frame start on the device
    // clock) to the instant you want the stamp to mean, e.g. mid-exposure.
    // Unmeasured on okkhi: needs an external reference (LED or IMU).
    ip.stamp_offset_s = declare_parameter("stamp_offset_s", 0.0);
    // v4l2 controls: a control is applied only if the parameter is set.
    // (No sentinel value: brightness and hue are valid when negative.)
    for (const auto & name : Camera::controlNames()) {
      declare_parameter(name, rclcpp::PARAMETER_INTEGER);
      rclcpp::Parameter p;
      if (get_parameter(name, p) && p.get_type() == rclcpp::PARAMETER_INTEGER) {
        ip.controls.emplace_back(name, static_cast<int>(p.as_int()));
      }
    }
    // GPU depth. Declared in every build so one params file works with and
    // without CUDA.
    depth_enable_ = declare_parameter("depth.enable", true);
    ip.depth.disparity_size = declare_parameter("depth.disparity_size", 128);
    ip.depth.paths = declare_parameter("depth.paths", 8);
    ip.depth.p1 = declare_parameter("depth.p1", 10);
    ip.depth.p2 = declare_parameter("depth.p2", 120);
    ip.depth.uniqueness = static_cast<float>(declare_parameter("depth.uniqueness", 0.95));
    ip.depth.max_depth = static_cast<float>(declare_parameter("depth.max_depth", 20.0));
    ip.depth.cloud_stride = declare_parameter("depth.cloud_stride", 2);
    ip.depth.disparity_offset =
      static_cast<float>(declare_parameter("depth.disparity_offset", 0.0));
    // Post-filters (okkhi-sdk DepthParams; defaults = SDK defaults).
    ip.depth.speckle_filter = declare_parameter("depth.speckle_filter", true);
    ip.depth.speckle_radius = declare_parameter("depth.speckle_radius", 4);
    ip.depth.speckle_min_support = declare_parameter("depth.speckle_min_support", 20);
    ip.depth.speckle_max_diff =
      static_cast<float>(declare_parameter("depth.speckle_max_diff", 1.0));
    ip.depth.confidence_threshold = declare_parameter("depth.confidence_threshold", 0);
    ip.depth.temporal_filter = declare_parameter("depth.temporal_filter", false);
    ip.depth.temporal_alpha = static_cast<float>(declare_parameter("depth.temporal_alpha", 0.4));
    ip.depth.temporal_max_diff =
      static_cast<float>(declare_parameter("depth.temporal_max_diff", 1.0));
    ip.depth.hole_fill_max_gap = declare_parameter("depth.hole_fill_max_gap", 0);
    ip.depth.mask_left_band = declare_parameter("depth.mask_left_band", false);
    ip.log = [this](LogLevel l, const std::string & m) {
        switch (l) {
          case LogLevel::kDebug: RCLCPP_DEBUG(get_logger(), "%s", m.c_str()); break;
          case LogLevel::kInfo: RCLCPP_INFO(get_logger(), "%s", m.c_str()); break;
          case LogLevel::kWarn: RCLCPP_WARN(get_logger(), "%s", m.c_str()); break;
          case LogLevel::kError: RCLCPP_ERROR(get_logger(), "%s", m.c_str()); break;
        }
      };

    // Calibration: both eyes or neither (the SDK rectifies and computes depth
    // only for a calibrated pair).
    const auto lp = resolve(left_url), rp = resolve(right_url);
    if (!lp.empty() && !rp.empty()) {
      ip.left_calibration = lp;
      ip.right_calibration = rp;
      // Loaded here too, so CameraInfo and depth do not depend on the device
      // being present at start. A parse error fails the node, as before.
      calib_.left = loadCalibration(lp);
      calib_.right = loadCalibration(rp);
    } else {
      RCLCPP_WARN(
        get_logger(), "No usable calibration pair: publishing uncalibrated CameraInfo "
        "(K/P zero). Rectified topics and depth are disabled.");
    }

    // Plain rclcpp publishers (not image_transport: its compressed plugin
    // would pull OpenCV into the runtime). Default reliable QoS.
    pub_l_ = create_publisher<RosImage>("left/image_raw", rclcpp::QoS(5));
    pub_r_ = create_publisher<RosImage>("right/image_raw", rclcpp::QoS(5));
    pub_li_ = create_publisher<CameraInfo>("left/camera_info", rclcpp::QoS(5));
    pub_ri_ = create_publisher<CameraInfo>("right/camera_info", rclcpp::QoS(5));
    pub_l_rect_ = create_publisher<RosImage>("left/image_rect", rclcpp::QoS(5));
    pub_r_rect_ = create_publisher<RosImage>("right/image_rect", rclcpp::QoS(5));

    // First open here, so a bad mode or calibration fails the node at start.
    // A missing device is retried by the grab thread.
    const Status st = cam_.open(ip_);
    if (st == Status::kInvalidArgument || st == Status::kNotCalibrated) {
      throw std::runtime_error(std::string("okkhi-sdk open: ") + toString(st));
    }
    setup_infos();
    setup_depth();

    running_ = true;
    t_rate_ = std::chrono::steady_clock::now();
    grab_thread_ = std::thread([this] {grab_loop();});
    rate_timer_ = create_wall_timer(std::chrono::seconds(10), [this] {log_rates();});
  }

  ~StereoNode() override
  {
    running_ = false;
    depth_box_.stop();
    if (grab_thread_.joinable()) {
      grab_thread_.join();
    }
    if (depth_thread_.joinable()) {
      depth_thread_.join();
    }
    cam_.close();
  }

private:
  struct DepthJob
  {
    Image l, r;
    int64_t stamp_ns{0};
  };

  // package://, file:// and ~ to a readable path; "" if unusable.
  std::string resolve(std::string url)
  {
    if (url.empty()) {
      return "";
    }
    if (url.rfind("file://", 0) == 0) {
      url = url.substr(7);
    } else if (url.rfind("package://", 0) == 0) {
      const auto rest = url.substr(10);
      const auto slash = rest.find('/');
      try {
        url = ament_index_cpp::get_package_share_directory(rest.substr(0, slash)) +
          (slash == std::string::npos ? "" : rest.substr(slash));
      } catch (const std::exception & e) {
        RCLCPP_WARN(get_logger(), "Cannot resolve %s: %s", url.c_str(), e.what());
        return "";
      }
    }
    if (!url.empty() && url[0] == '~') {
      const char * home = std::getenv("HOME");
      url = std::string(home ? home : "") + url.substr(1);
    }
    if (access(url.c_str(), R_OK) != 0) {
      RCLCPP_WARN(get_logger(), "Calibration file not found: %s", url.c_str());
      return "";
    }
    RCLCPP_INFO(get_logger(), "Loaded calibration %s", url.c_str());
    return url;
  }

  static CameraInfo to_info(const CameraCalibration & c, int w, int h, const std::string & frame)
  {
    CameraInfo i;
    i.header.frame_id = frame;
    i.width = w;
    i.height = h;
    if (c.calibrated()) {
      i.distortion_model = c.distortion_model;
      i.d = c.d;
      std::copy(c.k.begin(), c.k.end(), i.k.begin());
      std::copy(c.r.begin(), c.r.end(), i.r.begin());
      std::copy(c.p.begin(), c.p.end(), i.p.begin());
    }
    return i;
  }

  void setup_infos()
  {
    const auto & c = calib_;
    const int w = ip_.width / 2, h = ip_.height;
    left_info_ = to_info(c.left, w, h, left_frame_);
    right_info_ = to_info(c.right, w, h, right_frame_);
    calibrated_ = c.calibrated();
    if (calibrated_) {
      model_l_ = std::make_unique<PinholeModel>(c.left);
      model_r_ = std::make_unique<PinholeModel>(c.right);
    }
  }

  void setup_depth()
  {
    if (!depth_enable_) {
      RCLCPP_INFO(get_logger(), "GPU depth disabled (depth.enable false)");
      return;
    }
    if (!DepthEngine::compiledWithCuda()) {
      RCLCPP_WARN(get_logger(), "GPU depth not available: okkhi-sdk was built without CUDA");
      return;
    }
    if (!calibrated_) {
      RCLCPP_WARN(get_logger(), "GPU depth off: needs both calibrations");
      return;
    }
    const auto & pl = left_info_.p;
    geom_ = stereoGeometry(calib_, ip_.depth.max_depth, ip_.depth.disparity_offset);
    // Rectified intrinsics for the depth image (distortion already removed):
    // K = P[:3, :3] of the left camera, D = 0, R = I.
    depth_info_ = left_info_;
    depth_info_.distortion_model = "plumb_bob";
    depth_info_.d.assign(5, 0.0);
    depth_info_.k = {pl[0], pl[1], pl[2], pl[4], pl[5], pl[6], pl[8], pl[9], pl[10]};
    depth_info_.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    pub_depth_ = create_publisher<RosImage>("depth/image", rclcpp::QoS(5));
    pub_depth_info_ = create_publisher<CameraInfo>("depth/camera_info", rclcpp::QoS(5));
    pub_disp_ = create_publisher<stereo_msgs::msg::DisparityImage>("disparity", rclcpp::QoS(5));
    pub_points_ = create_publisher<sensor_msgs::msg::PointCloud2>("points", rclcpp::QoS(5));
    depth_on_ = true;
    depth_thread_ = std::thread([this] {depth_loop();});
  }

  bool depth_wanted() const
  {
    return depth_on_ && pub_depth_->get_subscription_count() +
           pub_disp_->get_subscription_count() + pub_points_->get_subscription_count() > 0;
  }

  // ROS stamp: the SDK's realtime stamp is the same instant on the system
  // clock (computed at capture from the monotonic device-clock stamp).
  static builtin_interfaces::msg::Time ros_time(int64_t ns)
  {
    return rclcpp::Time(ns, RCL_SYSTEM_TIME);
  }

  // Moves the SDK image buffer into the message (no copy).
  static std::unique_ptr<RosImage> to_msg(Image & im, const std_msgs::msg::Header & h)
  {
    auto m = std::make_unique<RosImage>();
    m->header = h;
    m->height = im.height;
    m->width = im.width;
    m->encoding = "bgr8";
    m->is_bigendian = 0;
    m->step = im.width * 3;
    m->data.swap(im.data);
    return m;
  }

  void grab_loop()
  {
    Frame f;
    while (running_ && rclcpp::ok()) {
      if (!cam_.isOpened()) {
        if (cam_.open(ip_) != Status::kOk) {
          std::this_thread::sleep_for(std::chrono::duration<double>(ip_.reopen_delay_s));
          continue;
        }
      }
      // Rectification runs here, after raw is published, so it never delays
      // the raw topics (grab() could rectify, but before returning).
      const auto st = cam_.grab(f, GrabParams{}, 1000);
      if (st != Status::kOk) {
        continue;  // timeout (the SDK reopens a lost device) or bad frame (counted)
      }
      const auto t0 = std::chrono::steady_clock::now();
      std_msgs::msg::Header h;
      h.stamp = ros_time(f.stamp_realtime_ns);
      // Hand copies of the eyes to the depth thread first; the raw buffers
      // are then moved into the messages.
      const bool want_depth = depth_wanted();
      DepthJob job;
      if (want_depth) {
        job.l = f.left;
        job.r = f.right;
        job.stamp_ns = f.stamp_realtime_ns;
      }
      h.frame_id = left_frame_;
      auto l = to_msg(f.left, h);
      h.frame_id = right_frame_;
      auto r = to_msg(f.right, h);
      auto li = std::make_unique<CameraInfo>(left_info_);
      auto ri = std::make_unique<CameraInfo>(right_info_);
      li->header.stamp = h.stamp;
      ri->header.stamp = h.stamp;
      // Raw first, by const reference (no copy without intra-process), so
      // the images stay available for rectification.
      pub_l_->publish(*l);
      pub_r_->publish(*r);
      pub_li_->publish(std::move(li));
      pub_ri_->publish(std::move(ri));
      publish_rect(*l, model_l_.get(), pub_l_rect_);
      publish_rect(*r, model_r_.get(), pub_r_rect_);
      if (want_depth) {
        depth_box_.put(job);
      }
      const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      ++n_published_;
      pub_ms_sum_ = pub_ms_sum_ + ms;
    }
  }

  void publish_rect(
    const RosImage & raw, const PinholeModel * model,
    const rclcpp::Publisher<RosImage>::SharedPtr & pub)
  {
    if (!model || pub->get_subscription_count() == 0) {
      return;
    }
    auto out = std::make_unique<RosImage>();
    out->header = raw.header;
    out->height = raw.height;
    out->width = raw.width;
    out->encoding = raw.encoding;
    out->step = raw.step;
    out->data.resize(raw.data.size());
    model->rectifyImage(raw.data.data(), out->data.data());
    pub->publish(std::move(out));
  }

  // Owns the DepthEngine (CUDA buffers) for its whole life. Any CUDA failure
  // disables depth; raw and rectified images keep running.
  void depth_loop()
  {
    std::unique_ptr<DepthEngine> eng;
    try {
      eng = std::make_unique<DepthEngine>(calib_, ip_.depth);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(get_logger(), "GPU depth off: %s", e.what());
      depth_on_ = false;
      return;
    }
    RCLCPP_INFO(
      get_logger(), "GPU depth on %s: libSGM %d paths, disparity %d (min range %.2f m), "
      "subpixel, cloud stride %d, max depth %.1f m, delta cx %.3f px, disparity offset %.2f px",
      eng->deviceName().c_str(), ip_.depth.paths, ip_.depth.disparity_size, eng->minRange(),
      ip_.depth.cloud_stride, ip_.depth.max_depth, geom_.delta_cx,
      geom_.disparity_offset);
    DepthJob job;
    DepthOutput out;
    while (running_) {
      if (!depth_box_.take(job)) {
        return;
      }
      const bool want_depth = pub_depth_->get_subscription_count() > 0;
      const bool want_disp = pub_disp_->get_subscription_count() > 0;
      const bool want_cloud = pub_points_->get_subscription_count() > 0;
      const auto t0 = std::chrono::steady_clock::now();
      try {
        eng->compute(job.l, job.r, want_depth, want_disp, want_cloud, &out);
      } catch (const std::exception & e) {
        RCLCPP_ERROR(get_logger(), "GPU depth failed, disabled: %s", e.what());
        depth_on_ = false;
        return;
      }
      std_msgs::msg::Header hd;
      hd.stamp = ros_time(job.stamp_ns);
      hd.frame_id = left_frame_;
      const int w = out.width, h = out.height;
      if (want_depth) {
        auto img = std::make_unique<RosImage>();
        img->header = hd;
        img->height = h;
        img->width = w;
        img->encoding = "32FC1";
        img->step = w * sizeof(float);
        img->data.resize(out.depth.size() * sizeof(float));
        std::memcpy(img->data.data(), out.depth.data(), img->data.size());
        auto info = std::make_unique<CameraInfo>(depth_info_);
        info->header = hd;
        pub_depth_->publish(std::move(img));
        pub_depth_info_->publish(std::move(info));
      }
      if (want_disp) {
        auto m = std::make_unique<stereo_msgs::msg::DisparityImage>();
        m->header = hd;
        m->image.header = hd;
        m->image.height = h;
        m->image.width = w;
        m->image.encoding = "32FC1";
        m->image.step = w * sizeof(float);
        m->image.data.resize(out.disparity.size() * sizeof(float));
        std::memcpy(m->image.data.data(), out.disparity.data(), m->image.data.size());
        m->f = geom_.fx;
        m->t = geom_.baseline;
        m->min_disparity = 0.0f;  // invalid pixels are -1
        m->max_disparity = static_cast<float>(ip_.depth.disparity_size);
        m->delta_d = 1.0f / 16.0f;  // libSGM subpixel step
        m->valid_window.width = w;
        m->valid_window.height = h;
        pub_disp_->publish(std::move(m));
      }
      if (want_cloud) {
        auto pc = std::make_unique<sensor_msgs::msg::PointCloud2>();
        pc->header = hd;
        pc->height = out.cloud_height;
        pc->width = out.cloud_width;
        pc->is_bigendian = false;
        pc->is_dense = false;
        pc->point_step = sizeof(PointXYZRGB);
        pc->row_step = pc->point_step * pc->width;
        const char * names[4] = {"x", "y", "z", "rgb"};
        for (uint32_t k = 0; k < 4; ++k) {
          sensor_msgs::msg::PointField fld;
          fld.name = names[k];
          fld.offset = 4 * k;
          fld.datatype = sensor_msgs::msg::PointField::FLOAT32;
          fld.count = 1;
          pc->fields.push_back(fld);
        }
        pc->data.resize(out.cloud.size() * sizeof(PointXYZRGB));
        std::memcpy(pc->data.data(), out.cloud.data(), pc->data.size());
        pub_points_->publish(std::move(pc));
      }
      const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      ++n_depth_;
      depth_ms_sum_ = depth_ms_sum_ + ms;
      if (ms > depth_ms_max_) {
        depth_ms_max_ = ms;
      }
    }
  }

  void log_rates()
  {
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - t_rate_).count();
    t_rate_ = now;
    const Stats s = cam_.stats();
    const auto d = [](uint64_t a, uint64_t b) {return static_cast<unsigned long>(a - b);};  // NOLINT
    const uint64_t np = n_published_.exchange(0);
    const double pms = pub_ms_sum_.exchange(0.0);
    RCLCPP_INFO(
      get_logger(),
      "publish rate %.1f Hz | captured %lu, published %lu, stale dropped %lu, bad %lu, "
      "held (clock warm-up) %lu, metadata misses (stamp estimated) %lu | "
      "publish %.1f ms/frame", np / dt, d(s.captured, last_.captured),
      static_cast<unsigned long>(np), d(s.stale_dropped, last_.stale_dropped),  // NOLINT
      d(s.bad, last_.bad), d(s.held_warmup, last_.held_warmup),
      d(s.metadata_misses, last_.metadata_misses), np ? pms / np : 0.0);
    if (depth_on_) {
      const uint64_t dd = depth_box_.dropped();
      const uint64_t nd = n_depth_.exchange(0);
      const double sum = depth_ms_sum_.exchange(0.0);
      RCLCPP_INFO(
        get_logger(), "depth rate %.1f Hz | computed %lu, stale dropped %lu | "
        "%.1f ms/frame (max %.1f)%s", nd / dt, static_cast<unsigned long>(nd),  // NOLINT
        d(dd, depth_dropped_last_), nd ? sum / nd : 0.0, depth_ms_max_.exchange(0.0),
        depth_wanted() ? "" : " (idle: no depth/disparity/points subscriber)");
      depth_dropped_last_ = dd;
    }
    last_ = s;
  }

  InitParams ip_;
  Camera cam_;
  StereoCalibration calib_;
  std::string left_frame_, right_frame_;
  CameraInfo left_info_, right_info_, depth_info_;
  bool calibrated_{false};
  bool depth_enable_{true};
  StereoGeometry geom_{};
  std::unique_ptr<PinholeModel> model_l_, model_r_;

  rclcpp::Publisher<RosImage>::SharedPtr pub_l_, pub_r_, pub_l_rect_, pub_r_rect_;
  rclcpp::Publisher<CameraInfo>::SharedPtr pub_li_, pub_ri_;
  rclcpp::Publisher<RosImage>::SharedPtr pub_depth_;
  rclcpp::Publisher<CameraInfo>::SharedPtr pub_depth_info_;
  rclcpp::Publisher<stereo_msgs::msg::DisparityImage>::SharedPtr pub_disp_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_points_;

  std::thread grab_thread_, depth_thread_;
  std::atomic<bool> running_{false}, depth_on_{false};
  Mailbox<DepthJob> depth_box_;
  rclcpp::TimerBase::SharedPtr rate_timer_;
  std::chrono::steady_clock::time_point t_rate_;
  Stats last_;
  uint64_t depth_dropped_last_{0};
  std::atomic<uint64_t> n_published_{0}, n_depth_{0};
  std::atomic<double> pub_ms_sum_{0.0}, depth_ms_sum_{0.0}, depth_ms_max_{0.0};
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

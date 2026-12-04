// okkhi-sdk camera: the GXIVISION-LS1M02 stereo module over raw V4L2.
//
//   okkhi::Camera cam;
//   okkhi::InitParams ip;
//   ip.left_calibration = "left_1280x720.yaml";
//   ip.right_calibration = "right_1280x720.yaml";
//   if (cam.open(ip) != okkhi::Status::kOk) { ... }
//   okkhi::Frame f;
//   okkhi::GrabParams gp;
//   gp.depth = true;
//   while (cam.grab(f, gp) == okkhi::Status::kOk) { use f.left, f.depth.depth ... }
//
// A capture thread dequeues every frame, stamps it (UVC device clock when
// available) and keeps only the newest undecoded frame. grab() takes that
// frame and decodes it, then optionally rectifies it and computes depth, on
// the calling thread. If grab() is slower than the camera, older frames are
// dropped and counted, never queued.
//
// Threads: call open/grab/close from one thread. stats(),
// setControl() and getControl() may be called from any thread.
#ifndef OKKHI_SDK__CAMERA_HPP_
#define OKKHI_SDK__CAMERA_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "okkhi_sdk/calibration.hpp"
#include "okkhi_sdk/depth_engine.hpp"
#include "okkhi_sdk/types.hpp"

namespace okkhi
{

struct InitParams
{
  std::string device{"/dev/v4l/by-id/usb-VNV_USB_Camera-video-index0"};
  // UVC metadata node (per-frame PTS/SCR) for device-clock stamps. Empty
  // disables it: stamps fall back to USB arrival (~35 ms after frame start).
  std::string metadata_device{"/dev/v4l/by-id/usb-VNV_USB_Camera-video-index1"};
  int width{2560}, height{720};   // full side-by-side frame: 2560x720, 1280x480, 1280x360
  int fps{30};
  std::string fourcc{"MJPG"};     // MJPG or YUYV
  // CameraInfo YAML files for this mode (per-eye size). Empty: no rectified
  // images and no depth.
  std::string left_calibration, right_calibration;
  int num_buffers{4};
  double reopen_delay_s{1.0};     // the capture thread reopens a lost device
  double stamp_offset_s{0.0};     // added to every stamp
  // V4L2 controls applied at every (re)open, in this order. Names: see
  // Camera::controlNames().
  std::vector<std::pair<std::string, int>> controls;
  DepthParams depth;
  LogFn log;                      // default: stderr
};

struct GrabParams
{
  bool rectify_left{false}, rectify_right{false};
  bool depth{false}, disparity{false}, cloud{false};
};

struct Frame
{
  uint64_t frame_number{0};       // counts delivered capture frames since open()
  int64_t stamp_mono_ns{0};       // host CLOCK_MONOTONIC
  int64_t stamp_realtime_ns{0};   // host CLOCK_REALTIME, same instant
  StampSource stamp_source{StampSource::kNone};
  Image left, right;              // raw BGR eyes
  Image left_rect, right_rect;    // empty unless asked for and calibrated
  bool has_depth{false};
  DepthOutput depth;              // filled when has_depth
};

struct Stats
{
  uint64_t captured{0};           // frames handed to grab()
  uint64_t grabbed{0};            // frames decoded by grab()
  uint64_t stale_dropped{0};      // newer frame arrived before grab() took it
  uint64_t bad{0};                // V4L2 error flag or undecodable frame
  uint64_t held_warmup{0};        // held while the device clock fit starts
  uint64_t metadata_misses{0};    // stamp estimated (frame had no metadata)
  uint64_t reopens{0};
  StampSource stamp_source{StampSource::kNone};
  double device_clock_mhz{0.0};
};

// Range of one V4L2 control (VIDIOC_QUERYCTRL). For menus, min..max are the
// menu indices and menu_items holds their names (empty name = not offered).
struct ControlInfo
{
  std::string name;
  int minimum{0}, maximum{0}, step{1}, default_value{0};
  bool is_boolean{false}, is_menu{false}, inactive{false};
  std::vector<std::string> menu_items;
};

struct DeviceInfo
{
  std::string path;               // /dev/videoN
  std::vector<std::string> by_id; // /dev/v4l/by-id links to it
  std::string card, driver, bus;
  bool video_capture{false}, metadata_capture{false};
  bool okkhi{false};              // advertises a known okkhi stereo mode
  std::vector<std::string> modes; // e.g. "MJPG 2560x720@30"
};

class Camera
{
public:
  Camera();
  ~Camera();
  Camera(const Camera &) = delete;
  Camera & operator=(const Camera &) = delete;

  // Validates the mode, loads calibration, opens and starts streaming.
  Status open(const InitParams & params);
  void close();
  bool isOpened() const;

  // Waits up to timeout_ms for a frame newer than the last one grabbed.
  // Depth asked for but unavailable: images are still filled, has_depth is
  // false and the first failure is logged.
  Status grab(Frame & frame, const GrabParams & gp = GrabParams{}, int timeout_ms = 1000);

  const StereoCalibration & calibration() const;
  bool calibrated() const;
  // Created on the first depth grab; nullptr before or if unavailable.
  const DepthEngine * depthEngine() const;

  Status setControl(const std::string & name, int value);
  Status getControl(const std::string & name, int * value) const;
  static std::vector<std::string> controlNames();
  // Range, default and type of a control on the open device. kDeviceError
  // if the device does not offer it.
  Status queryControl(const std::string & name, ControlInfo * info) const;

  Stats stats() const;
  const InitParams & params() const;

  static std::vector<DeviceInfo> listDevices();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace okkhi

#endif  // OKKHI_SDK__CAMERA_HPP_

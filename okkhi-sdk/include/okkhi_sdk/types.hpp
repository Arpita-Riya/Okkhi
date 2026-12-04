// okkhi-sdk common types.
#ifndef OKKHI_SDK__TYPES_HPP_
#define OKKHI_SDK__TYPES_HPP_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace okkhi
{

enum class Status
{
  kOk = 0,
  kTimeout,           // no new frame within the timeout (device may be reopening)
  kNotOpen,
  kAlreadyOpen,
  kInvalidArgument,
  kDeviceError,
  kBadFrame,          // a frame arrived but could not be decoded; grab again
  kNotCalibrated,
  kDepthUnavailable,  // built without CUDA, no GPU, or no calibration
};
const char * toString(Status s);

// Where a frame stamp comes from, best first.
enum class StampSource
{
  kNone = 0,
  kDequeue,     // host clock when the driver dequeued the buffer
  kUsbArrival,  // V4L2 buffer time: USB arrival of the frame's first packet
  kDevicePts,   // UVC PTS (frame start on the camera clock) mapped to host time
};
const char * toString(StampSource s);

enum class LogLevel { kDebug = 0, kInfo, kWarn, kError };
using LogFn = std::function<void (LogLevel, const std::string &)>;

// Packed 8-bit image, row-major, step = width * channels. Colour is BGR.
struct Image
{
  int width{0}, height{0}, channels{0};
  std::vector<uint8_t> data;
  bool empty() const {return data.empty();}
};

// One point of the organised cloud: x y z in metres in the left rectified
// optical frame (z forward, x right, y down), NaN where invalid; rgb packs
// 0x00RRGGBB in the float's bits (PCL / PointCloud2 convention).
struct PointXYZRGB
{
  float x, y, z;
  float rgb;
};

}  // namespace okkhi

#endif  // OKKHI_SDK__TYPES_HPP_

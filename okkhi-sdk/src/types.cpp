#include "okkhi_sdk/types.hpp"

namespace okkhi
{

const char * toString(Status s)
{
  switch (s) {
    case Status::kOk: return "ok";
    case Status::kTimeout: return "timeout";
    case Status::kNotOpen: return "not open";
    case Status::kAlreadyOpen: return "already open";
    case Status::kInvalidArgument: return "invalid argument";
    case Status::kDeviceError: return "device error";
    case Status::kBadFrame: return "bad frame";
    case Status::kNotCalibrated: return "not calibrated";
    case Status::kDepthUnavailable: return "depth unavailable";
  }
  return "unknown";
}

const char * toString(StampSource s)
{
  switch (s) {
    case StampSource::kNone: return "none";
    case StampSource::kDequeue: return "now() at dequeue";
    case StampSource::kUsbArrival: return "V4L2 buffer time (USB arrival of first packet)";
    case StampSource::kDevicePts: return "device PTS via UVC SCR clock fit (frame start)";
  }
  return "unknown";
}

}  // namespace okkhi

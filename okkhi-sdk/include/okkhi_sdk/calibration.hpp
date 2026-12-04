// okkhi-sdk calibration: one eye's pinhole calibration in the ROS
// CameraInfo YAML layout (camera_calibration_parsers format), without ROS.
#ifndef OKKHI_SDK__CALIBRATION_HPP_
#define OKKHI_SDK__CALIBRATION_HPP_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace okkhi
{

// Field names match sensor_msgs/CameraInfo so code ports one to one.
struct CameraCalibration
{
  std::string name;               // camera_name
  uint32_t width{0}, height{0};   // one eye
  std::string distortion_model;   // "plumb_bob" (5 D) or "rational_polynomial" (8 D)
  std::vector<double> d;
  std::array<double, 9> k{};      // raw intrinsics, row-major
  std::array<double, 9> r{};      // rectification rotation
  std::array<double, 12> p{};     // rectified projection (right eye: P[3] = -fx * B)

  bool calibrated() const {return k[0] != 0.0 && p[0] != 0.0;}
};

struct StereoCalibration
{
  CameraCalibration left, right;
  // Baseline in metres, -P_r[3] / P_r[0].
  double baseline() const {return right.p[0] != 0.0 ? -right.p[3] / right.p[0] : 0.0;}
  bool calibrated() const {return left.calibrated() && right.calibrated();}
};

// Reads a CameraInfo YAML file. Accepts "file://" and a leading "~".
// Throws std::runtime_error on a missing file or a malformed calibration.
CameraCalibration loadCalibration(const std::string & path);

// Human-readable summary: per eye raw K (fx fy cx cy), distortion, R as
// angles, rectified P; stereo baseline, fx * B, rectified field of view and
// the minimum range at 128 / 256 disparities. Used by okkhi-calib-info and
// okkhi Explorer (Tools > Camera intrinsics).
std::string describeCalibration(const StereoCalibration & c);

}  // namespace okkhi

#endif  // OKKHI_SDK__CALIBRATION_HPP_

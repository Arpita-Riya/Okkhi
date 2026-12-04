// okkhi pinhole camera model: in-house, no OpenCV (okkhi rule).
//
// Built from a CameraCalibration (CameraInfo layout) (K, D, R, P). Supports the two distortion
// models okkhi's calibration can produce: rational_polynomial
// (D = k1 k2 p1 p2 k3 k4 k5 k6) and plumb_bob (D = k1 k2 p1 p2 k3, treated
// as rational with k4..k6 = 0). All geometry is computed in double: okkhi's
// rational coefficients were large and nearly cancelled (k2 ~ 123, k5 ~ 112,
// 2026-12-01 calibration; the 2026-12-03 calibration is k1k2 plumb_bob).
//
// Conventions follow ROS / image_geometry:
//   raw pixel     = pixel in the distorted camera image (K, D)
//   rectified px  = pixel in the rectified image (P, after rotation R)
//   project3dToPixel / projectPixelTo3dRay work in the rectified frame.
#ifndef OKKHI_SDK__PINHOLE_MODEL_HPP_
#define OKKHI_SDK__PINHOLE_MODEL_HPP_

#include <array>
#include <cstdint>
#include <vector>

#include "okkhi_sdk/calibration.hpp"

namespace okkhi
{

struct Point2 { double x; double y; };
struct Point3 { double x; double y; double z; };

class PinholeModel
{
public:
  // Throws std::invalid_argument for an uncalibrated CameraInfo (K or P
  // zero), an unsupported distortion model or the wrong number of D values.
  explicit PinholeModel(const CameraCalibration & info);

  int width() const {return width_;}
  int height() const {return height_;}

  // Lens distortion on normalised coordinates (z = 1).
  Point2 distort(Point2 n) const;
  // Inverse of distort(). Gauss-Newton; returns false if it does not
  // converge (outside the model's monotonic range).
  bool undistort(Point2 d, Point2 * n) const;

  // Raw (distorted) pixel <-> rectified pixel.
  bool rectifyPoint(Point2 raw, Point2 * rect) const;
  Point2 unrectifyPoint(Point2 rect) const;

  // project3dToPixel: 3D point in the LEFT rectified frame (the stereo
  // reference; P includes Tx) to this camera's rectified pixel.
  // projectPixelTo3dRay: rectified pixel to a ray (z = 1) from THIS
  // camera's optical centre.
  Point2 project3dToPixel(Point3 p) const;
  Point3 projectPixelTo3dRay(Point2 rect) const;

  // Baseline in metres from this camera's P (-Tx / fx). Positive for the
  // right camera of a stereo pair, 0 for the left.
  double baseline() const {return -P_[3] / P_[0];}

  // Rectify a bgr8 image of width() x height() (step = width * 3) through a
  // lookup table built once at construction. Bilinear, 1/256 px weights;
  // samples outside the raw image are 0.
  void rectifyImage(const uint8_t * src, uint8_t * dst) const;

  // Source (raw) coordinate for every rectified pixel, row-major; used to
  // verify the table against OpenCV offline.
  void rectifyMap(std::vector<float> * map_x, std::vector<float> * map_y) const;

private:
  struct Tap
  {
    uint32_t idx;   // top-left source pixel, or kInvalid
    uint16_t wx;    // 0..255, weight of the right column
    uint16_t wy;    // 0..255, weight of the bottom row
  };
  static constexpr uint32_t kInvalid = 0xFFFFFFFFu;

  void buildTable() const;

  int width_{0}, height_{0};
  std::array<double, 9> K_{}, R_{};
  std::array<double, 12> P_{};
  std::array<double, 8> D_{};  // k1 k2 p1 p2 k3 k4 k5 k6
  std::array<double, 9> Rt_Pinv_{};  // R^T * inv(P[:, :3]) for rectified -> normalised raw
  mutable std::vector<Tap> table_;
};

}  // namespace okkhi

#endif  // OKKHI_SDK__PINHOLE_MODEL_HPP_

// okkhi-sdk GPU depth: rectify -> libSGM (CUDA) -> depth, disparity and an
// organised XYZRGB cloud. Separate from Camera so an application can run
// depth on its own thread while it keeps grabbing images at full rate.
//
// Create, use and destroy an engine on one thread.
#ifndef OKKHI_SDK__DEPTH_ENGINE_HPP_
#define OKKHI_SDK__DEPTH_ENGINE_HPP_

#include <memory>
#include <string>
#include <vector>

#include "okkhi_sdk/calibration.hpp"
#include "okkhi_sdk/depth_math.hpp"
#include "okkhi_sdk/types.hpp"

namespace okkhi
{

struct DepthParams
{
  int disparity_size{128};  // 64, 128 or 256. Minimum range = fx * B / (D - 1)
  int paths{8};             // SGM aggregation paths: 4 or 8
  int p1{10}, p2{120};      // SGM smoothness penalties
  float uniqueness{0.95f};
  float max_depth{20.0f};   // metres; farther is reported invalid
  float disparity_offset{0.0f};  // px subtracted from every disparity (see StereoGeometry)
  int cloud_stride{2};      // cloud keeps every n-th row and column

  // ---- post-filters, run on the GPU after SGM, in this order
  // Speckle: drop a pixel unless >= speckle_min_support pixels in its
  // (2 r + 1)^2 window agree within speckle_max_diff px. Removes the small
  // isolated blobs SGM leaves on low texture and at occlusion edges.
  bool speckle_filter{true};
  int speckle_radius{4};          // 1..8
  int speckle_min_support{20};
  float speckle_max_diff{1.0f};   // px
  // Confidence 0..100 (texture x local agreement); pixels below the
  // threshold become invalid. 0 keeps everything; 15 is the knee (see preset).
  int confidence_threshold{0};
  // Temporal (static scenes): per-pixel running average while the disparity
  // stays within temporal_max_diff px; a larger change restarts it.
  bool temporal_filter{false};
  float temporal_alpha{0.4f};     // weight of the new frame, (0, 1]
  float temporal_max_diff{1.0f};  // px
  // Row hole fill: gaps up to this many px take the farther neighbour.
  // 0 = off. Never invents an obstacle nearer than its surroundings.
  int hole_fill_max_gap{0};
  // Left band: at column u the matcher can only search disparities 0..u,
  // so a near object in the first disparity_size columns is matched at too
  // small a disparity and reads FARTHER than it is. true = report those
  // columns invalid (a left invalid band); costs
  // disparity_size / width of the view (20 % at 256, 10 % at 128).
  bool mask_left_band{false};

  bool operator==(const DepthParams & o) const
  {
    return disparity_size == o.disparity_size && paths == o.paths && p1 == o.p1 &&
           p2 == o.p2 && uniqueness == o.uniqueness && max_depth == o.max_depth &&
           disparity_offset == o.disparity_offset && cloud_stride == o.cloud_stride &&
           speckle_filter == o.speckle_filter && speckle_radius == o.speckle_radius &&
           speckle_min_support == o.speckle_min_support &&
           speckle_max_diff == o.speckle_max_diff &&
           confidence_threshold == o.confidence_threshold &&
           temporal_filter == o.temporal_filter && temporal_alpha == o.temporal_alpha &&
           temporal_max_diff == o.temporal_max_diff && hole_fill_max_gap == o.hole_fill_max_gap &&
           mask_left_band == o.mask_left_band;
  }
  bool operator!=(const DepthParams & o) const {return !(*this == o);}
};

// Named starting points (depth modes). Each is a full DepthParams.
enum class DepthPreset
{
  kPerformance,  // 128 disparities, 4 paths, light filtering
  kQuality,      // 256 disparities, 8 paths, speckle filter (default)
  kNavigation,   // Quality + confidence >= 15: about 5x fewer outliers
  kStatic,       // Quality + temporal filter + hole fill: for still scenes
};
DepthParams depthPreset(DepthPreset p, float disparity_offset = 0.0f);
const char * toString(DepthPreset p);

// Outputs of one depth computation, one eye size (width x height).
struct DepthOutput
{
  int width{0}, height{0};
  std::vector<float> depth;      // metres, NaN = invalid
  std::vector<float> disparity;  // pixels, subpixel (1/16), -1 = invalid
  int cloud_width{0}, cloud_height{0};
  std::vector<PointXYZRGB> cloud;
  std::vector<uint8_t> confidence;  // 0..100, 0 = invalid; filled with depth
  void clear() {depth.clear(); disparity.clear(); cloud.clear(); confidence.clear();}
};

class DepthEngine
{
public:
  // Throws std::runtime_error if the SDK was built without CUDA, no GPU is
  // usable or the calibration is incomplete; std::invalid_argument for bad
  // parameters.
  DepthEngine(const StereoCalibration & calib, const DepthParams & params);
  ~DepthEngine();
  DepthEngine(const DepthEngine &) = delete;
  DepthEngine & operator=(const DepthEngine &) = delete;

  // left_raw, right_raw: unrectified BGR eyes at the calibration size. Fills
  // only the outputs asked for; the others are left empty.
  void compute(
    const Image & left_raw, const Image & right_raw, bool want_depth, bool want_disparity,
    bool want_cloud, DepthOutput * out);

  // Forget the temporal filter's history (after the camera jumps).
  void resetTemporal();
  // Self-calibration: remove a measured vertical misalignment. dy(u, v) =
  // a + b * un + c * vn px is where a left-image point appears in the right
  // rectified image, minus its left row (un, vn in [-1, 1] across the
  // image; SelfCalibrator measures it). The right image is resampled so
  // that dy becomes 0. Pass zeros to undo. Changes no calibration file.
  void setRowCorrection(float a, float b, float c);

  // Rectified left intrinsics and baseline: the depth image's camera model
  // (K = left P[:3, :3], no distortion).
  const StereoGeometry & geometry() const;
  const DepthParams & params() const;
  double minRange() const;  // metres
  std::string deviceName() const;

  // True if the SDK was built with CUDA (a GPU may still be missing).
  static bool compiledWithCuda();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Geometry used by the depth engine, from a stereo calibration.
StereoGeometry stereoGeometry(
  const StereoCalibration & calib, float max_depth, float disparity_offset = 0.0f);

}  // namespace okkhi

#endif  // OKKHI_SDK__DEPTH_ENGINE_HPP_

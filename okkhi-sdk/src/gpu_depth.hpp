// okkhi GPU depth stage: rectify (from the PinholeModel maps) -> libSGM
// disparity -> depth image and organized XYZRGB point cloud. CUDA types stay
// inside gpu_depth.cu; this header is plain C++.
//
// One instance owns all its device and pinned buffers, allocated once in
// the constructor. Use it from a single thread (create, process and destroy
// on the same thread). Every CUDA failure throws std::runtime_error.
#ifndef OKKHI_SDK__GPU_DEPTH_HPP_
#define OKKHI_SDK__GPU_DEPTH_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "okkhi_sdk/depth_math.hpp"
#include "okkhi_sdk/types.hpp"

namespace okkhi
{

struct GpuDepthConfig
{
  int width{0}, height{0};          // one eye, rectified size = raw size
  // Raw-image source coordinate for every rectified pixel, row-major
  // (PinholeModel::rectifyMap). Outside the raw image = invalid.
  std::vector<float> map_lx, map_ly, map_rx, map_ry;
  StereoGeometry geom{};
  int disparity_size{128};          // libSGM: 64, 128 or 256
  int paths{8};                     // SGM aggregation paths: 4 or 8
  int p1{10}, p2{120};
  float uniqueness{0.95f};
  int cloud_stride{2};              // point cloud keeps every n-th row/column
  // Post-filters (see DepthParams for meaning and defaults).
  bool speckle_filter{true};
  int speckle_radius{4};
  int speckle_min_support{20};
  float speckle_max_diff{1.0f};
  int confidence_threshold{0};
  bool temporal_filter{false};
  float temporal_alpha{0.4f};
  float temporal_max_diff{1.0f};
  int hole_fill_max_gap{0};
  bool mask_left_band{false};
};

class GpuDepth
{
public:
  explicit GpuDepth(const GpuDepthConfig & cfg);
  ~GpuDepth();
  GpuDepth(const GpuDepth &) = delete;
  GpuDepth & operator=(const GpuDepth &) = delete;

  // Inputs: raw bgr8 eyes, width x height, step = width * 3.
  // Outputs (resized as needed; pass nullptr to skip a download):
  //   depth:     metres, NaN = invalid, width x height
  //   disparity: pixels (subpixel), -1 = invalid, width x height
  //   cloud:     organized (width / stride) x (height / stride), NaN xyz
  //              where invalid
  //   confidence: 0..100 (100 = most reliable), 0 where invalid
  void process(
    const uint8_t * left_bgr, const uint8_t * right_bgr,
    std::vector<float> * depth, std::vector<float> * disparity,
    std::vector<PointXYZRGB> * cloud, std::vector<uint8_t> * confidence = nullptr);

  // Replace the right eye's rectification maps (self-calibration).
  void setRightMaps(const std::vector<float> & mx, const std::vector<float> & my);
  // Forget the temporal filter's history (after a jump or a settings change).
  void resetTemporal();

  int cloudWidth() const;
  int cloudHeight() const;
  std::string deviceName() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace okkhi

#endif  // OKKHI_SDK__GPU_DEPTH_HPP_

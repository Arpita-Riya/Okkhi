#include "okkhi_sdk/depth_engine.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <string>

#include "okkhi_sdk/pinhole_model.hpp"
#ifdef OKKHI_SDK_WITH_CUDA
#include "gpu_depth.hpp"
#endif

namespace okkhi
{

StereoGeometry stereoGeometry(
  const StereoCalibration & calib, float max_depth, float disparity_offset)
{
  const auto & pl = calib.left.p;
  const auto & pr = calib.right.p;
  StereoGeometry g{};
  g.fx = static_cast<float>(pl[0]);
  g.fy = static_cast<float>(pl[5]);
  g.cx = static_cast<float>(pl[2]);
  g.cy = static_cast<float>(pl[6]);
  g.baseline = static_cast<float>(calib.baseline());
  g.delta_cx = static_cast<float>(pl[2] - pr[2]);
  g.max_depth = max_depth;
  g.disparity_offset = disparity_offset;
  return g;
}

struct DepthEngine::Impl
{
  DepthParams params;
  StereoGeometry geom{};
  int width{0}, height{0};
  std::vector<float> map_rx, map_ry;   // calibrated right maps (row correction base)
#ifdef OKKHI_SDK_WITH_CUDA
  std::unique_ptr<GpuDepth> gpu;
#endif
};

DepthEngine::DepthEngine(const StereoCalibration & calib, const DepthParams & params)
: impl_(std::make_unique<Impl>())
{
#ifndef OKKHI_SDK_WITH_CUDA
  (void)calib;
  (void)params;
  throw std::runtime_error("okkhi-sdk was built without CUDA: no GPU depth");
#else
  if (!calib.calibrated()) {
    throw std::runtime_error("depth needs both eyes calibrated");
  }
  if (calib.left.width != calib.right.width || calib.left.height != calib.right.height) {
    throw std::invalid_argument("left and right calibrations differ in size");
  }
  impl_->params = params;
  impl_->width = static_cast<int>(calib.left.width);
  impl_->height = static_cast<int>(calib.left.height);
  impl_->geom = stereoGeometry(calib, params.max_depth, params.disparity_offset);
  PinholeModel ml(calib.left), mr(calib.right);
  GpuDepthConfig c;
  c.width = impl_->width;
  c.height = impl_->height;
  ml.rectifyMap(&c.map_lx, &c.map_ly);
  mr.rectifyMap(&c.map_rx, &c.map_ry);
  c.geom = impl_->geom;
  c.disparity_size = params.disparity_size;
  c.paths = params.paths;
  c.p1 = params.p1;
  c.p2 = params.p2;
  c.uniqueness = params.uniqueness;
  c.cloud_stride = params.cloud_stride;
  c.speckle_filter = params.speckle_filter;
  c.speckle_radius = params.speckle_radius;
  c.speckle_min_support = params.speckle_min_support;
  c.speckle_max_diff = params.speckle_max_diff;
  c.confidence_threshold = params.confidence_threshold;
  c.temporal_filter = params.temporal_filter;
  c.temporal_alpha = params.temporal_alpha;
  c.temporal_max_diff = params.temporal_max_diff;
  c.hole_fill_max_gap = params.hole_fill_max_gap;
  c.mask_left_band = params.mask_left_band;
  impl_->map_rx = c.map_rx;
  impl_->map_ry = c.map_ry;
  impl_->gpu = std::make_unique<GpuDepth>(c);
#endif
}

DepthEngine::~DepthEngine() = default;

void DepthEngine::compute(
  const Image & l, const Image & r, bool want_depth, bool want_disparity, bool want_cloud,
  DepthOutput * out)
{
#ifndef OKKHI_SDK_WITH_CUDA
  (void)l; (void)r; (void)want_depth; (void)want_disparity; (void)want_cloud; (void)out;
  throw std::runtime_error("okkhi-sdk was built without CUDA");
#else
  const int w = impl_->width, h = impl_->height;
  if (l.width != w || l.height != h || l.channels != 3 || r.width != w || r.height != h ||
    r.channels != 3 || l.data.size() != static_cast<size_t>(w) * h * 3 ||
    r.data.size() != l.data.size())
  {
    throw std::invalid_argument("DepthEngine::compute: images must be BGR at the calibration size");
  }
  out->width = w;
  out->height = h;
  out->clear();
  impl_->gpu->process(
    l.data.data(), r.data.data(), want_depth ? &out->depth : nullptr,
    want_disparity ? &out->disparity : nullptr, want_cloud ? &out->cloud : nullptr,
    want_depth ? &out->confidence : nullptr);
  out->cloud_width = want_cloud ? impl_->gpu->cloudWidth() : 0;
  out->cloud_height = want_cloud ? impl_->gpu->cloudHeight() : 0;
#endif
}

void DepthEngine::resetTemporal()
{
#ifdef OKKHI_SDK_WITH_CUDA
  impl_->gpu->resetTemporal();
#endif
}

void DepthEngine::setRowCorrection(float a, float b, float c)
{
#ifdef OKKHI_SDK_WITH_CUDA
  // The right rectified pixel (u, v) samples the raw image at map(u, v).
  // Content that sits dy px lower than in the left image is moved up by
  // sampling map(u, v + dy): resample the calibrated map at a shifted row
  // (linear in v; the maps are smooth, so this is exact for small dy).
  const int w = impl_->width, h = impl_->height;
  std::vector<float> mx(impl_->map_rx.size()), my(impl_->map_ry.size());
  for (int v = 0; v < h; ++v) {
    const float vn = (v - 0.5f * (h - 1)) / (0.5f * (h - 1));
    for (int u = 0; u < w; ++u) {
      const float un = (u - 0.5f * (w - 1)) / (0.5f * (w - 1));
      const float vs = v + (a + b * un + c * vn);
      const int v0 = std::min(std::max(static_cast<int>(std::floor(vs)), 0), h - 2);
      const float t = std::min(std::max(vs - v0, 0.0f), 1.0f);
      const size_t i0 = static_cast<size_t>(v0) * w + u, i1 = i0 + w;
      const size_t i = static_cast<size_t>(v) * w + u;
      mx[i] = impl_->map_rx[i0] + t * (impl_->map_rx[i1] - impl_->map_rx[i0]);
      my[i] = impl_->map_ry[i0] + t * (impl_->map_ry[i1] - impl_->map_ry[i0]);
    }
  }
  impl_->gpu->setRightMaps(mx, my);
#else
  (void)a; (void)b; (void)c;
#endif
}

DepthParams depthPreset(DepthPreset p, float disparity_offset)
{
  DepthParams d;
  d.disparity_offset = disparity_offset;
  d.disparity_size = 256;
  d.paths = 8;
  switch (p) {
    case DepthPreset::kPerformance:
      d.disparity_size = 128;
      d.paths = 4;
      d.speckle_radius = 2;
      d.speckle_min_support = 6;
      break;
    case DepthPreset::kQuality:
      break;
    case DepthPreset::kNavigation:
      // 15: knee of the sweep on 40 saved pairs (valid 64 -> 54 %, pixels off
      // their local median by > 1 px 2.4 -> 0.5 %). 40 kept only 25 %.
      d.confidence_threshold = 15;
      break;
    case DepthPreset::kStatic:
      d.temporal_filter = true;
      d.hole_fill_max_gap = 8;
      break;
  }
  return d;
}

const char * toString(DepthPreset p)
{
  switch (p) {
    case DepthPreset::kPerformance: return "performance";
    case DepthPreset::kQuality: return "quality";
    case DepthPreset::kNavigation: return "navigation";
    case DepthPreset::kStatic: return "static";
  }
  return "?";
}

const StereoGeometry & DepthEngine::geometry() const {return impl_->geom;}
const DepthParams & DepthEngine::params() const {return impl_->params;}

double DepthEngine::minRange() const
{
  return impl_->geom.fx * impl_->geom.baseline / (impl_->params.disparity_size - 1);
}

std::string DepthEngine::deviceName() const
{
#ifdef OKKHI_SDK_WITH_CUDA
  return impl_->gpu->deviceName();
#else
  return "";
#endif
}

bool DepthEngine::compiledWithCuda()
{
#ifdef OKKHI_SDK_WITH_CUDA
  return true;
#else
  return false;
#endif
}

}  // namespace okkhi

// okkhi GPU depth stage. See include/okkhi/gpu_depth.hpp.
#include "gpu_depth.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "libsgm.h"

namespace okkhi
{
namespace
{

void check(cudaError_t e, const char * what)
{
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
  }
}

template<typename T>
T * dev_alloc(size_t n, const char * what)
{
  void * p = nullptr;
  check(cudaMalloc(&p, n * sizeof(T)), what);
  return static_cast<T *>(p);
}

// Bilinear remap of one bgr8 eye into gray (for SGM), an optional bgr8
// copy (left eye, for cloud colour) and a validity mask (source inside the
// raw image).
__global__ void remap_kernel(
  const uint8_t * __restrict__ src, const float * __restrict__ mx,
  const float * __restrict__ my, int w, int h,
  uint8_t * __restrict__ gray, uint8_t * __restrict__ bgr, uint8_t * __restrict__ valid)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= w || v >= h) {
    return;
  }
  const int i = v * w + u;
  const float x = mx[i], y = my[i];
  if (!(x >= 0.0f && y >= 0.0f && x <= w - 1.0f && y <= h - 1.0f)) {
    gray[i] = 0;
    valid[i] = 0;
    if (bgr) {
      bgr[3 * i] = bgr[3 * i + 1] = bgr[3 * i + 2] = 0;
    }
    return;
  }
  const int x0 = min(static_cast<int>(x), w - 2);
  const int y0 = min(static_cast<int>(y), h - 2);
  const float fx = x - x0, fy = y - y0;
  const uint8_t * p00 = src + 3 * (y0 * w + x0);
  const uint8_t * p01 = p00 + 3;
  const uint8_t * p10 = p00 + 3 * w;
  const uint8_t * p11 = p10 + 3;
  float c[3];
  for (int k = 0; k < 3; ++k) {
    const float top = p00[k] + fx * (p01[k] - p00[k]);
    const float bot = p10[k] + fx * (p11[k] - p10[k]);
    c[k] = top + fy * (bot - top);
  }
  gray[i] = static_cast<uint8_t>(fminf(0.114f * c[0] + 0.587f * c[1] + 0.299f * c[2] + 0.5f, 255.0f));
  valid[i] = 1;
  if (bgr) {
    for (int k = 0; k < 3; ++k) {
      bgr[3 * i + k] = static_cast<uint8_t>(fminf(c[k] + 0.5f, 255.0f));
    }
  }
}

// libSGM disparity (fixed point, x SUBPIXEL_SCALE) -> float disparity in
// pixels before the bias correction; -1 = invalid.
__global__ void disp_kernel(
  const uint16_t * __restrict__ disp16, const uint8_t * __restrict__ valid_l, int w, int h,
  int invalid, float scale, float d_max, StereoGeometry g, float * __restrict__ disp)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= w || v >= h) {
    return;
  }
  const int i = v * w + u;
  // libSGM's output is signed in a 16-bit buffer: invalid = (min_disp - 1)
  // * SUBPIXEL_SCALE = -16, which reads back as 65520 if taken as unsigned.
  const int raw = static_cast<int16_t>(disp16[i]);
  float d = -1.0f;
  if (raw != invalid && raw >= 0 && valid_l[i]) {
    d = raw / scale;
    // A disparity at the top of the search range is usually an object
    // closer than the minimum range (fx * B / D) matched wrongly: it would
    // report the obstacle FARTHER than it is. Treat it as invalid.
    if (!(d < d_max) || disparityToDepth(g, d) < 0.0f) {
      d = -1.0f;
    }
  }
  disp[i] = d;
}

// Speckle filter: a pixel survives only if at least min_support pixels in
// its (2r+1)^2 window agree with it within max_diff. Removes the small
// isolated blobs SGM leaves on low texture and at occlusions.
__global__ void speckle_kernel(
  const float * __restrict__ in, int w, int h, int r, int min_support, float max_diff,
  float * __restrict__ out)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= w || v >= h) {
    return;
  }
  const int i = v * w + u;
  const float d = in[i];
  if (d < 0.0f) {
    out[i] = -1.0f;
    return;
  }
  int support = 0;
  for (int dv = -r; dv <= r; ++dv) {
    const int vv = v + dv;
    if (vv < 0 || vv >= h) {
      continue;
    }
    const float * row = in + vv * w;
    for (int du = -r; du <= r; ++du) {
      const int uu = u + du;
      if (uu >= 0 && uu < w) {
        const float e = row[uu];
        support += (e >= 0.0f && fabsf(e - d) <= max_diff) ? 1 : 0;
      }
    }
  }
  out[i] = support >= min_support ? d : -1.0f;
}

// Confidence 0..100 from (a) horizontal texture of the left image (stereo
// matches along rows, so only horizontal gradients help) and (b) local
// disparity agreement in a 5x5 window. Pixels below the threshold become
// invalid.
__global__ void confidence_kernel(
  const float * __restrict__ in, const uint8_t * __restrict__ gray, int w, int h,
  int threshold, float * __restrict__ out, uint8_t * __restrict__ conf)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= w || v >= h) {
    return;
  }
  const int i = v * w + u;
  const float d = in[i];
  if (d < 0.0f) {
    out[i] = -1.0f;
    conf[i] = 0;
    return;
  }
  float grad = 0.0f, sum = 0.0f, sum2 = 0.0f;
  int nv = 0, nt = 0;
  for (int dv = -2; dv <= 2; ++dv) {
    const int vv = min(max(v + dv, 0), h - 1);
    for (int du = -2; du <= 2; ++du) {
      const int uu = min(max(u + du, 1), w - 2);
      grad += fabsf(static_cast<float>(gray[vv * w + uu + 1]) - gray[vv * w + uu - 1]);
      ++nt;
      const float e = in[vv * w + min(max(u + du, 0), w - 1)];
      if (e >= 0.0f) {
        sum += e;
        sum2 += e * e;
        ++nv;
      }
    }
  }
  const float tex = fminf(grad / nt / 12.0f, 1.0f);           // 12 grey levels / 2 px = full
  const float mean = sum / nv;
  const float sd = sqrtf(fmaxf(sum2 / nv - mean * mean, 0.0f));
  const float agree = (nv / 25.0f) * __expf(-sd / 0.75f);     // 0.75 px spread halves it
  const int c = static_cast<int>(100.0f * sqrtf(tex) * agree + 0.5f);
  conf[i] = static_cast<uint8_t>(max(c, 1));
  out[i] = c >= threshold ? d : -1.0f;
}

// Temporal filter (opt-in): exponential average of the disparity per pixel
// while it stays within max_diff of its history; a larger change (motion)
// restarts the history at once, so moving objects do not smear.
__global__ void temporal_kernel(
  const float * __restrict__ in, int n, float alpha, float max_diff, float * __restrict__ hist,
  float * __restrict__ out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float d = in[i];
  const float p = hist[i];
  float o = d;
  if (d >= 0.0f && p >= 0.0f && fabsf(d - p) <= max_diff) {
    o = p + alpha * (d - p);
  }
  hist[i] = o;
  out[i] = o;
}

// Hole filling (opt-in): along each row, a gap of at most max_gap invalid
// pixels between two valid ones takes the FARTHER (smaller) disparity of
// the two, so a fill never invents an obstacle closer than its surroundings.
__global__ void hole_fill_kernel(float * __restrict__ d, int w, int h, int max_gap)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= h) {
    return;
  }
  float * row = d + v * w;
  int last = -1;
  for (int u = 0; u < w; ++u) {
    if (row[u] < 0.0f) {
      continue;
    }
    if (last >= 0 && u - last - 1 > 0 && u - last - 1 <= max_gap) {
      const float f = fminf(row[last], row[u]);
      for (int k = last + 1; k < u; ++k) {
        row[k] = f;
      }
    }
    last = u;
  }
}

// Filtered disparity -> depth (metres, NaN invalid) and the published
// disparity (bias removed, -1 invalid).
__global__ void depth_kernel(
  const float * __restrict__ in, int n, int w, int min_u, StereoGeometry g,
  float * __restrict__ depth, float * __restrict__ disp)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float d = (i % w) < min_u ? -1.0f : in[i];
  float z = d >= 0.0f ? disparityToDepth(g, d) : -1.0f;
  depth[i] = z > 0.0f ? z : nanf("");
  disp[i] = z > 0.0f ? d - g.disparity_offset : -1.0f;
}

// Organized, strided XYZRGB cloud from the depth image.
__global__ void cloud_kernel(
  const float * __restrict__ depth, const uint8_t * __restrict__ bgr, int w, int stride,
  int cw, int ch, StereoGeometry g, PointXYZRGB * __restrict__ out)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (j >= cw || i >= ch) {
    return;
  }
  const int u = j * stride, v = i * stride;
  const int s = v * w + u;
  const float z = depth[s];
  PointXYZRGB p;
  if (isnan(z)) {
    p.x = p.y = p.z = nanf("");
  } else {
    pixelToPoint(g, static_cast<float>(u), static_cast<float>(v), z, &p.x, &p.y);
    p.z = z;
  }
  const uint32_t rgb = (static_cast<uint32_t>(bgr[3 * s + 2]) << 16) |
    (static_cast<uint32_t>(bgr[3 * s + 1]) << 8) | bgr[3 * s];
  p.rgb = __uint_as_float(rgb);
  out[i * cw + j] = p;
}

}  // namespace

struct GpuDepth::Impl
{
  GpuDepthConfig cfg;
  int w{0}, h{0}, cw{0}, ch{0};
  size_t n{0};
  cudaStream_t stream{nullptr};
  uint8_t * h_in{nullptr};                 // pinned, both raw eyes
  uint8_t * d_in{nullptr};                 // both raw eyes
  float * d_mx[2]{}, * d_my[2]{};
  uint8_t * d_gray[2]{}, * d_valid[2]{}, * d_bgr_l{nullptr};
  uint16_t * d_disp16{nullptr};
  float * d_depth{nullptr}, * d_disp{nullptr};
  float * d_fa{nullptr}, * d_fb{nullptr}, * d_hist{nullptr};   // filter ping-pong + history
  uint8_t * d_conf{nullptr};
  PointXYZRGB * d_cloud{nullptr};
  std::unique_ptr<sgm::StereoSGM> sgm;
  std::string device;

  ~Impl()
  {
    sgm.reset();
    cudaFree(d_in);
    for (int e = 0; e < 2; ++e) {
      cudaFree(d_mx[e]);
      cudaFree(d_my[e]);
      cudaFree(d_gray[e]);
      cudaFree(d_valid[e]);
    }
    cudaFree(d_bgr_l);
    cudaFree(d_disp16);
    cudaFree(d_depth);
    cudaFree(d_disp);
    cudaFree(d_fa);
    cudaFree(d_fb);
    cudaFree(d_hist);
    cudaFree(d_conf);
    cudaFree(d_cloud);
    cudaFreeHost(h_in);
    if (stream) {
      cudaStreamDestroy(stream);
    }
  }
};

GpuDepth::GpuDepth(const GpuDepthConfig & cfg)
: impl_(std::make_unique<Impl>())
{
  auto & m = *impl_;
  m.cfg = cfg;
  m.w = cfg.width;
  m.h = cfg.height;
  m.n = static_cast<size_t>(m.w) * m.h;
  if (m.w <= 1 || m.h <= 1 || cfg.map_lx.size() != m.n || cfg.map_ly.size() != m.n ||
    cfg.map_rx.size() != m.n || cfg.map_ry.size() != m.n)
  {
    throw std::invalid_argument("GpuDepth: image size and rectification maps disagree");
  }
  if (cfg.disparity_size != 64 && cfg.disparity_size != 128 && cfg.disparity_size != 256) {
    throw std::invalid_argument("GpuDepth: disparity_size must be 64, 128 or 256");
  }
  if (cfg.cloud_stride < 1) {
    throw std::invalid_argument("GpuDepth: cloud_stride must be >= 1");
  }
  m.cw = m.w / cfg.cloud_stride;
  m.ch = m.h / cfg.cloud_stride;

  int dev = 0;
  check(cudaGetDevice(&dev), "cudaGetDevice");
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
  m.device = prop.name;

  check(cudaStreamCreate(&m.stream), "cudaStreamCreate");
  check(cudaMallocHost(reinterpret_cast<void **>(&m.h_in), 6 * m.n), "cudaMallocHost");
  m.d_in = dev_alloc<uint8_t>(6 * m.n, "input");
  const std::vector<float> * maps[2][2] = {{&cfg.map_lx, &cfg.map_ly}, {&cfg.map_rx, &cfg.map_ry}};
  for (int e = 0; e < 2; ++e) {
    m.d_mx[e] = dev_alloc<float>(m.n, "map");
    m.d_my[e] = dev_alloc<float>(m.n, "map");
    check(cudaMemcpy(m.d_mx[e], maps[e][0]->data(), m.n * sizeof(float),
      cudaMemcpyHostToDevice), "map upload");
    check(cudaMemcpy(m.d_my[e], maps[e][1]->data(), m.n * sizeof(float),
      cudaMemcpyHostToDevice), "map upload");
    m.d_gray[e] = dev_alloc<uint8_t>(m.n, "gray");
    m.d_valid[e] = dev_alloc<uint8_t>(m.n, "valid");
  }
  m.d_bgr_l = dev_alloc<uint8_t>(3 * m.n, "bgr");
  m.d_disp16 = dev_alloc<uint16_t>(m.n, "disparity16");
  m.d_depth = dev_alloc<float>(m.n, "depth");
  m.d_disp = dev_alloc<float>(m.n, "disparity");
  m.d_fa = dev_alloc<float>(m.n, "filter");
  m.d_fb = dev_alloc<float>(m.n, "filter");
  m.d_hist = dev_alloc<float>(m.n, "temporal");
  m.d_conf = dev_alloc<uint8_t>(m.n, "confidence");
  resetTemporal();
  m.d_cloud = dev_alloc<PointXYZRGB>(static_cast<size_t>(m.cw) * m.ch, "cloud");

  if (cfg.speckle_radius < 1 || cfg.speckle_radius > 8 || cfg.confidence_threshold < 0 ||
    cfg.confidence_threshold > 100 || cfg.temporal_alpha <= 0.0f || cfg.temporal_alpha > 1.0f ||
    cfg.hole_fill_max_gap < 0)
  {
    throw std::invalid_argument("GpuDepth: filter parameters out of range");
  }
  if (cfg.paths != 4 && cfg.paths != 8) {
    throw std::invalid_argument("GpuDepth: paths must be 4 or 8");
  }
  const sgm::StereoSGM::Parameters p(cfg.p1, cfg.p2, cfg.uniqueness, true,
    cfg.paths == 8 ? sgm::PathType::SCAN_8PATH : sgm::PathType::SCAN_4PATH);
  m.sgm = std::make_unique<sgm::StereoSGM>(m.w, m.h, cfg.disparity_size, 8, 16,
    sgm::EXECUTE_INOUT_CUDA2CUDA, p);
}

GpuDepth::~GpuDepth() = default;

int GpuDepth::cloudWidth() const {return impl_->cw;}
int GpuDepth::cloudHeight() const {return impl_->ch;}
std::string GpuDepth::deviceName() const {return impl_->device;}

void GpuDepth::resetTemporal()
{
  auto & m = *impl_;
  // -1.0f everywhere: 0xBF800000 is not a byte pattern, so fill on the host.
  std::vector<float> neg(m.n, -1.0f);
  check(cudaMemcpy(m.d_hist, neg.data(), m.n * sizeof(float), cudaMemcpyHostToDevice),
    "temporal reset");
}

void GpuDepth::setRightMaps(const std::vector<float> & mx, const std::vector<float> & my)
{
  auto & m = *impl_;
  if (mx.size() != m.n || my.size() != m.n) {
    throw std::invalid_argument("GpuDepth::setRightMaps: wrong map size");
  }
  check(cudaStreamSynchronize(m.stream), "sync");
  check(cudaMemcpy(m.d_mx[1], mx.data(), m.n * sizeof(float), cudaMemcpyHostToDevice), "map");
  check(cudaMemcpy(m.d_my[1], my.data(), m.n * sizeof(float), cudaMemcpyHostToDevice), "map");
  resetTemporal();
}

void GpuDepth::process(
  const uint8_t * left_bgr, const uint8_t * right_bgr,
  std::vector<float> * depth, std::vector<float> * disparity,
  std::vector<PointXYZRGB> * cloud, std::vector<uint8_t> * confidence)
{
  auto & m = *impl_;
  const size_t eye = 3 * m.n;
  std::memcpy(m.h_in, left_bgr, eye);
  std::memcpy(m.h_in + eye, right_bgr, eye);
  check(cudaMemcpyAsync(m.d_in, m.h_in, 2 * eye, cudaMemcpyHostToDevice, m.stream), "upload");

  const dim3 blk(32, 8);
  const dim3 grd((m.w + blk.x - 1) / blk.x, (m.h + blk.y - 1) / blk.y);
  remap_kernel<<<grd, blk, 0, m.stream>>>(m.d_in, m.d_mx[0], m.d_my[0], m.w, m.h,
    m.d_gray[0], m.d_bgr_l, m.d_valid[0]);
  remap_kernel<<<grd, blk, 0, m.stream>>>(m.d_in + eye, m.d_mx[1], m.d_my[1], m.w, m.h,
    m.d_gray[1], nullptr, m.d_valid[1]);
  check(cudaGetLastError(), "remap kernel");
  // libSGM runs on the default stream: finish our stream first.
  check(cudaStreamSynchronize(m.stream), "remap");
  m.sgm->execute(m.d_gray[0], m.d_gray[1], m.d_disp16);
  check(cudaDeviceSynchronize(), "libSGM");

  const auto & c = m.cfg;
  disp_kernel<<<grd, blk, 0, m.stream>>>(m.d_disp16, m.d_valid[0], m.w, m.h,
    m.sgm->get_invalid_disparity(), static_cast<float>(sgm::StereoSGM::SUBPIXEL_SCALE),
    static_cast<float>(c.disparity_size - 1), c.geom, m.d_fa);
  float * cur = m.d_fa, * nxt = m.d_fb;
  if (c.speckle_filter) {
    speckle_kernel<<<grd, blk, 0, m.stream>>>(cur, m.w, m.h, c.speckle_radius,
      c.speckle_min_support, c.speckle_max_diff, nxt);
    std::swap(cur, nxt);
  }
  // Confidence is always computed (cheap); threshold 0 keeps every pixel.
  confidence_kernel<<<grd, blk, 0, m.stream>>>(cur, m.d_gray[0], m.w, m.h,
    c.confidence_threshold, nxt, m.d_conf);
  std::swap(cur, nxt);
  const int n = static_cast<int>(m.n);
  const int b1 = 256, g1 = (n + b1 - 1) / b1;
  if (c.temporal_filter) {
    temporal_kernel<<<g1, b1, 0, m.stream>>>(cur, n, c.temporal_alpha, c.temporal_max_diff,
      m.d_hist, nxt);
    std::swap(cur, nxt);
  }
  if (c.hole_fill_max_gap > 0) {
    hole_fill_kernel<<<(m.h + 127) / 128, 128, 0, m.stream>>>(cur, m.w, m.h, c.hole_fill_max_gap);
  }
  depth_kernel<<<g1, b1, 0, m.stream>>>(cur, n, m.w, c.mask_left_band ? c.disparity_size : 0,
    c.geom, m.d_depth, m.d_disp);
  check(cudaGetLastError(), "depth kernels");
  if (cloud) {
    const dim3 cg((m.cw + blk.x - 1) / blk.x, (m.ch + blk.y - 1) / blk.y);
    cloud_kernel<<<cg, blk, 0, m.stream>>>(m.d_depth, m.d_bgr_l, m.w, m.cfg.cloud_stride,
      m.cw, m.ch, m.cfg.geom, m.d_cloud);
    check(cudaGetLastError(), "cloud kernel");
  }
  if (depth) {
    depth->resize(m.n);
    check(cudaMemcpyAsync(depth->data(), m.d_depth, m.n * sizeof(float),
      cudaMemcpyDeviceToHost, m.stream), "depth download");
  }
  if (disparity) {
    disparity->resize(m.n);
    check(cudaMemcpyAsync(disparity->data(), m.d_disp, m.n * sizeof(float),
      cudaMemcpyDeviceToHost, m.stream), "disparity download");
  }
  if (confidence) {
    confidence->resize(m.n);
    check(cudaMemcpyAsync(confidence->data(), m.d_conf, m.n, cudaMemcpyDeviceToHost, m.stream),
      "confidence download");
  }
  if (cloud) {
    cloud->resize(static_cast<size_t>(m.cw) * m.ch);
    check(cudaMemcpyAsync(cloud->data(), m.d_cloud, cloud->size() * sizeof(PointXYZRGB),
      cudaMemcpyDeviceToHost, m.stream), "cloud download");
  }
  check(cudaStreamSynchronize(m.stream), "download");
}

}  // namespace okkhi

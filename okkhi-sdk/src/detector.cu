// okkhi object detection: TensorRT engine + GPU letterbox + CPU NMS.
// See include/okkhi_sdk/detector.hpp.
#include "okkhi_sdk/detector.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

class TrtLogger : public nvinfer1::ILogger
{
public:
  std::string last_error;
  void log(Severity s, const char * msg) noexcept override
  {
    if (s <= Severity::kERROR) {
      last_error = msg;
      std::fprintf(stderr, "[okkhi_detect] TensorRT: %s\n", msg);
    }
  }
};

// Letterbox (Ultralytics LetterBox: scale to fit, centred, pad 114) of a
// bgr8 image into a float RGB CHW tensor in [0, 1], bilinear with
// half-pixel centres like cv2.resize(INTER_LINEAR).
__global__ void letterbox_kernel(
  const uint8_t * __restrict__ src, int sw, int sh, float * __restrict__ dst, int dw, int dh,
  float scale, int pad_x, int pad_y, int nw, int nh)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) {
    return;
  }
  const int plane = dw * dh;
  const int o = y * dw + x;
  const int lx = x - pad_x, ly = y - pad_y;
  if (lx < 0 || ly < 0 || lx >= nw || ly >= nh) {
    const float v = 114.0f / 255.0f;
    dst[o] = v;
    dst[plane + o] = v;
    dst[2 * plane + o] = v;
    return;
  }
  float fx = (lx + 0.5f) / scale - 0.5f;
  float fy = (ly + 0.5f) / scale - 0.5f;
  fx = fminf(fmaxf(fx, 0.0f), sw - 1.0f);
  fy = fminf(fmaxf(fy, 0.0f), sh - 1.0f);
  const int x0 = min(static_cast<int>(fx), sw - 2), y0 = min(static_cast<int>(fy), sh - 2);
  const float ax = fx - x0, ay = fy - y0;
  const uint8_t * p00 = src + 3 * (y0 * sw + x0);
  const uint8_t * p01 = p00 + 3;
  const uint8_t * p10 = p00 + 3 * sw;
  const uint8_t * p11 = p10 + 3;
  for (int c = 0; c < 3; ++c) {
    const float top = p00[c] + ax * (p01[c] - p00[c]);
    const float bot = p10[c] + ax * (p11[c] - p10[c]);
    // BGR source -> RGB planes
    dst[(2 - c) * plane + o] = (top + ay * (bot - top)) / 255.0f;
  }
}

uint64_t fnv1a(const std::string & bytes)
{
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : bytes) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

std::string read_file(const std::string & path)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("cannot read " + path);
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Ultralytics writes "names" as a Python dict literal into the ONNX
// metadata: {0: 'person', 1: 'bicycle', ...}. Plain scan, no protobuf.
std::vector<std::string> names_from_onnx(const std::string & bytes)
{
  std::vector<std::string> out;
  const size_t start = bytes.find("{0: '");
  if (start == std::string::npos) {
    return out;
  }
  const size_t end = bytes.find('}', start);
  size_t i = start + 1;
  while (i < end) {
    const size_t colon = bytes.find(": '", i);
    if (colon == std::string::npos || colon > end) {
      break;
    }
    const size_t q = bytes.find('\'', colon + 3);
    if (q == std::string::npos || q > end) {
      break;
    }
    const int id = std::atoi(bytes.c_str() + bytes.find_first_of("0123456789", i));
    if (id != static_cast<int>(out.size())) {
      break;
    }
    out.push_back(bytes.substr(colon + 3, q - colon - 3));
    i = q + 1;
  }
  return out;
}

float iou(const Detection & a, const Detection & b)
{
  const float ix = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float iy = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = ix * iy;
  const float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0.0f;
}

template<typename T>
struct TrtDel
{
  void operator()(T * p) const {delete p;}
};
template<typename T>
using TrtPtr = std::unique_ptr<T, TrtDel<T>>;

}  // namespace

struct Detector::Impl
{
  DetectorParams p;
  TrtLogger logger;
  TrtPtr<nvinfer1::IRuntime> runtime;
  TrtPtr<nvinfer1::ICudaEngine> engine;
  TrtPtr<nvinfer1::IExecutionContext> ctx;
  std::string in_name, out_name;
  int in_w{0}, in_h{0}, channels{0}, anchors{0}, nc{0};
  float * d_in{nullptr};
  float * d_out{nullptr};
  uint8_t * d_img{nullptr};
  size_t img_cap{0};
  std::vector<float> h_out;
  cudaStream_t stream{nullptr};
  cudaEvent_t ev0{nullptr}, ev1{nullptr};
  std::vector<std::string> labels;
  std::string info;
  double last_ms{0.0};

  ~Impl()
  {
    ctx.reset();
    engine.reset();
    runtime.reset();
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_img);
    if (ev0) {cudaEventDestroy(ev0);}
    if (ev1) {cudaEventDestroy(ev1);}
    if (stream) {cudaStreamDestroy(stream);}
  }
};

Detector::Detector(const DetectorParams & params)
: impl_(std::make_unique<Impl>())
{
  auto & m = *impl_;
  m.p = params;
  const std::string onnx = read_file(params.onnx_path);
  int dev = 0;
  check(cudaGetDevice(&dev), "cudaGetDevice");
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");

  // Engine cache key: TensorRT version, GPU, precision, ONNX content.
  std::string cache_dir = params.engine_cache_dir;
  if (cache_dir.empty()) {
    const char * h = std::getenv("HOME");
    cache_dir = std::string(h ? h : "/tmp") + "/.cache/okkhi/engines";
  }
  std::filesystem::create_directories(cache_dir);
  char key[160];
  std::string gpu = prop.name;
  std::replace(gpu.begin(), gpu.end(), ' ', '_');
  std::snprintf(key, sizeof(key), "%s_trt%d_sm%d%d_%s_%016llx.engine",
    std::filesystem::path(params.onnx_path).stem().string().c_str(), getInferLibVersion(),
    prop.major, prop.minor, params.fp16 ? "fp16" : "fp32",
    static_cast<unsigned long long>(fnv1a(onnx)));
  const std::string engine_path = cache_dir + "/" + gpu + "_" + key;

  m.runtime.reset(nvinfer1::createInferRuntime(m.logger));
  bool cached = false;
  if (std::filesystem::exists(engine_path)) {
    const std::string blob = read_file(engine_path);
    m.engine.reset(m.runtime->deserializeCudaEngine(blob.data(), blob.size()));
    cached = m.engine != nullptr;
  }
  if (!m.engine) {
    std::fprintf(stderr, "[okkhi_detect] building TensorRT engine for %s (once, ~1 min)...\n",
      params.onnx_path.c_str());
    TrtPtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(m.logger));
    TrtPtr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));
    TrtPtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, m.logger));
    if (!parser->parseFromFile(params.onnx_path.c_str(),
      static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
    {
      throw std::runtime_error("ONNX parse failed: " + m.logger.last_error);
    }
    TrtPtr<nvinfer1::IBuilderConfig> cfg(builder->createBuilderConfig());
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ull << 30);
    if (params.fp16 && builder->platformHasFastFp16()) {
      cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }
    TrtPtr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*net, *cfg));
    if (!plan) {
      throw std::runtime_error("TensorRT build failed: " + m.logger.last_error);
    }
    std::ofstream(engine_path, std::ios::binary).write(
      static_cast<const char *>(plan->data()), static_cast<std::streamsize>(plan->size()));
    m.engine.reset(m.runtime->deserializeCudaEngine(plan->data(), plan->size()));
    if (!m.engine) {
      throw std::runtime_error("TensorRT deserialize failed: " + m.logger.last_error);
    }
  }
  m.ctx.reset(m.engine->createExecutionContext());

  for (int i = 0; i < m.engine->getNbIOTensors(); ++i) {
    const char * n = m.engine->getIOTensorName(i);
    const auto d = m.engine->getTensorShape(n);
    if (m.engine->getTensorIOMode(n) == nvinfer1::TensorIOMode::kINPUT) {
      if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3) {
        throw std::runtime_error("model input must be (1, 3, H, W)");
      }
      m.in_name = n;
      m.in_h = static_cast<int>(d.d[2]);
      m.in_w = static_cast<int>(d.d[3]);
    } else {
      if (d.nbDims != 3 || d.d[0] != 1 || d.d[1] < 5) {
        throw std::runtime_error("model output must be (1, 4 + classes, anchors) "
          "(YOLOv8 / YOLO11 detection export)");
      }
      m.out_name = n;
      m.channels = static_cast<int>(d.d[1]);
      m.anchors = static_cast<int>(d.d[2]);
    }
  }
  if (m.in_name.empty() || m.out_name.empty()) {
    throw std::runtime_error("model needs one input and one output");
  }
  m.nc = m.channels - 4;

  check(cudaStreamCreate(&m.stream), "stream");
  check(cudaEventCreate(&m.ev0), "event");
  check(cudaEventCreate(&m.ev1), "event");
  check(cudaMalloc(&m.d_in, sizeof(float) * 3 * m.in_w * m.in_h), "input");
  check(cudaMalloc(&m.d_out, sizeof(float) * m.channels * m.anchors), "output");
  m.h_out.resize(static_cast<size_t>(m.channels) * m.anchors);
  m.ctx->setTensorAddress(m.in_name.c_str(), m.d_in);
  m.ctx->setTensorAddress(m.out_name.c_str(), m.d_out);

  if (!params.labels_path.empty()) {
    std::ifstream f(params.labels_path);
    for (std::string l; std::getline(f, l);) {
      if (!l.empty()) {
        m.labels.push_back(l);
      }
    }
  } else {
    m.labels = names_from_onnx(onnx);
  }
  for (int i = static_cast<int>(m.labels.size()); i < m.nc; ++i) {
    m.labels.push_back("class " + std::to_string(i));
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s %s, %dx%d, %d classes%s",
    std::filesystem::path(params.onnx_path).filename().string().c_str(),
    params.fp16 ? "FP16" : "FP32", m.in_w, m.in_h, m.nc, cached ? " (cached engine)" : "");
  m.info = buf;
}

Detector::~Detector() = default;

int Detector::inputWidth() const {return impl_->in_w;}
int Detector::inputHeight() const {return impl_->in_h;}
int Detector::numClasses() const {return impl_->nc;}
const std::vector<std::string> & Detector::labels() const {return impl_->labels;}
std::string Detector::engineInfo() const {return impl_->info;}
double Detector::lastInferenceMs() const {return impl_->last_ms;}
void Detector::setScoreThreshold(float t) {impl_->p.score_threshold = t;}

std::vector<Detection> Detector::detect(const Image & bgr)
{
  auto & m = *impl_;
  if (bgr.channels != 3 || bgr.width < 2 || bgr.height < 2 ||
    bgr.data.size() != static_cast<size_t>(bgr.width) * bgr.height * 3)
  {
    throw std::invalid_argument("Detector::detect: expected a bgr8 image");
  }
  if (bgr.data.size() > m.img_cap) {
    cudaFree(m.d_img);
    check(cudaMalloc(&m.d_img, bgr.data.size()), "image");
    m.img_cap = bgr.data.size();
  }
  const float scale = std::min(static_cast<float>(m.in_w) / bgr.width,
      static_cast<float>(m.in_h) / bgr.height);
  const int nw = static_cast<int>(std::lround(bgr.width * scale));
  const int nh = static_cast<int>(std::lround(bgr.height * scale));
  const int pad_x = static_cast<int>(std::lround((m.in_w - nw) / 2.0 - 0.1));
  const int pad_y = static_cast<int>(std::lround((m.in_h - nh) / 2.0 - 0.1));

  check(cudaEventRecord(m.ev0, m.stream), "event");
  check(cudaMemcpyAsync(m.d_img, bgr.data.data(), bgr.data.size(), cudaMemcpyHostToDevice,
    m.stream), "upload");
  const dim3 blk(32, 8), grd((m.in_w + 31) / 32, (m.in_h + 7) / 8);
  letterbox_kernel<<<grd, blk, 0, m.stream>>>(m.d_img, bgr.width, bgr.height, m.d_in, m.in_w,
    m.in_h, scale, pad_x, pad_y, nw, nh);
  check(cudaGetLastError(), "letterbox");
  if (!m.ctx->enqueueV3(m.stream)) {
    throw std::runtime_error("TensorRT enqueue failed");
  }
  check(cudaMemcpyAsync(m.h_out.data(), m.d_out, m.h_out.size() * sizeof(float),
    cudaMemcpyDeviceToHost, m.stream), "download");
  check(cudaEventRecord(m.ev1, m.stream), "event");
  check(cudaStreamSynchronize(m.stream), "sync");
  float ms = 0;
  cudaEventElapsedTime(&ms, m.ev0, m.ev1);
  m.last_ms = ms;

  // Decode: per anchor the best class above the threshold.
  const int N = m.anchors;
  const float * o = m.h_out.data();
  std::vector<Detection> cand;
  for (int a = 0; a < N; ++a) {
    int best = -1;
    float bs = m.p.score_threshold;
    for (int c = 0; c < m.nc; ++c) {
      const float s = o[(4 + c) * N + a];
      if (s > bs) {
        bs = s;
        best = c;
      }
    }
    if (best < 0) {
      continue;
    }
    const float cx = o[a], cy = o[N + a], w = o[2 * N + a], h = o[3 * N + a];
    Detection d;
    d.class_id = best;
    d.score = bs;
    d.x1 = std::clamp((cx - w / 2 - pad_x) / scale, 0.0f, static_cast<float>(bgr.width));
    d.y1 = std::clamp((cy - h / 2 - pad_y) / scale, 0.0f, static_cast<float>(bgr.height));
    d.x2 = std::clamp((cx + w / 2 - pad_x) / scale, 0.0f, static_cast<float>(bgr.width));
    d.y2 = std::clamp((cy + h / 2 - pad_y) / scale, 0.0f, static_cast<float>(bgr.height));
    cand.push_back(d);
  }
  // Class-aware NMS, highest score first.
  std::sort(cand.begin(), cand.end(),
    [](const Detection & a, const Detection & b) {return a.score > b.score;});
  std::vector<Detection> out;
  for (const auto & d : cand) {
    bool keep = true;
    for (const auto & k : out) {
      if (k.class_id == d.class_id && iou(k, d) > m.p.nms_iou) {
        keep = false;
        break;
      }
    }
    if (keep) {
      out.push_back(d);
      out.back().label = m.labels[d.class_id];
      if (static_cast<int>(out.size()) >= m.p.max_detections) {
        break;
      }
    }
  }
  return out;
}

}  // namespace okkhi

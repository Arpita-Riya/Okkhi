// okkhi-example: open the camera, grab for N seconds, print rate, stamp
// source, stamp jitter and (with --depth) median depth and GPU time.
//   okkhi-example --left L.yaml --right R.yaml [--secs 10] [--depth] [--rect]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "okkhi_sdk/camera.hpp"

int main(int argc, char ** argv)
{
  okkhi::InitParams ip;
  okkhi::GrabParams gp;
  double secs = 10;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--left" && i + 1 < argc) {ip.left_calibration = argv[++i];}
    else if (a == "--right" && i + 1 < argc) {ip.right_calibration = argv[++i];}
    else if (a == "--device" && i + 1 < argc) {ip.device = argv[++i];}
    else if (a == "--secs" && i + 1 < argc) {secs = std::atof(argv[++i]);}
    else if (a == "--exposure" && i + 1 < argc) {
      ip.controls = {{"auto_exposure", 1}, {"exposure_time_absolute", std::atoi(argv[++i])}};
    } else if (a == "--depth") {gp.depth = true;}
    else if (a == "--cloud") {gp.cloud = true;}
    else if (a == "--rect") {gp.rectify_left = gp.rectify_right = true;}
    else {
      std::fprintf(stderr, "usage: %s [--left L.yaml --right R.yaml] [--secs S] [--depth] "
        "[--cloud] [--rect] [--exposure US100] [--device DEV]\n", argv[0]);
      return 2;
    }
  }
  okkhi::Camera cam;
  const auto st = cam.open(ip);
  if (st != okkhi::Status::kOk) {
    std::fprintf(stderr, "open: %s\n", okkhi::toString(st));
    return 1;
  }
  okkhi::Frame f;
  std::vector<double> dt_ms, grab_ms;
  std::vector<float> med_depth;
  int64_t last = 0;
  uint64_t frames = 0, last_number = 0, gaps = 0;
  const auto t0 = std::chrono::steady_clock::now();
  auto tg = t0;
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
    const auto s = cam.grab(f, gp, 2000);
    const auto now = std::chrono::steady_clock::now();
    if (s != okkhi::Status::kOk) {
      std::fprintf(stderr, "grab: %s\n", okkhi::toString(s));
      continue;
    }
    grab_ms.push_back(std::chrono::duration<double, std::milli>(now - tg).count());
    tg = now;
    if (last) {
      dt_ms.push_back((f.stamp_mono_ns - last) * 1e-6);
      gaps += f.frame_number - last_number - 1;
    }
    last = f.stamp_mono_ns;
    last_number = f.frame_number;
    ++frames;
    if (f.has_depth && !f.depth.depth.empty() && frames % 10 == 0) {
      std::vector<float> v;
      for (float z : f.depth.depth) {
        if (std::isfinite(z)) {v.push_back(z);}
      }
      if (!v.empty()) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        med_depth.push_back(v[v.size() / 2]);
        std::printf("frame %lu: median depth %.2f m, valid %.1f%%\n",
          static_cast<unsigned long>(f.frame_number), v[v.size() / 2],  // NOLINT
          100.0 * v.size() / f.depth.depth.size());
      }
    }
  }
  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const auto stt = cam.stats();
  double mean = 0, sd = 0;
  for (double d : dt_ms) {mean += d;}
  mean /= std::max<size_t>(1, dt_ms.size());
  for (double d : dt_ms) {sd += (d - mean) * (d - mean);}
  sd = std::sqrt(sd / std::max<size_t>(1, dt_ms.size()));
  std::sort(grab_ms.begin(), grab_ms.end());
  std::printf(
    "grabbed %lu frames in %.1f s = %.2f Hz; skipped (newer frame won) %lu\n"
    "stamp source: %s, device clock %.6f MHz\n"
    "stamp interval mean %.3f ms, sd %.3f ms\n"
    "grab-to-grab median %.1f ms\n"
    "stats: captured %lu, stale dropped %lu, bad %lu, held %lu, metadata misses %lu, reopens %lu\n",
    static_cast<unsigned long>(frames), el, frames / el,  // NOLINT
    static_cast<unsigned long>(gaps), okkhi::toString(stt.stamp_source),  // NOLINT
    stt.device_clock_mhz, mean, sd, grab_ms.empty() ? 0.0 : grab_ms[grab_ms.size() / 2],
    static_cast<unsigned long>(stt.captured), static_cast<unsigned long>(stt.stale_dropped),  // NOLINT
    static_cast<unsigned long>(stt.bad), static_cast<unsigned long>(stt.held_warmup),  // NOLINT
    static_cast<unsigned long>(stt.metadata_misses),  // NOLINT
    static_cast<unsigned long>(stt.reopens));  // NOLINT
  return 0;
}

// okkhi-enumerate: list V4L2 devices, flag okkhi stereo units, and
// optionally summarise a calibration pair.
//   okkhi-enumerate [left.yaml right.yaml]
#include <cstdio>
#include <exception>

#include "okkhi_sdk/camera.hpp"
#include "okkhi_sdk/depth_engine.hpp"

int main(int argc, char ** argv)
{
  const auto devs = okkhi::Camera::listDevices();
  int n = 0;
  for (const auto & d : devs) {
    std::printf(
      "%s  %s%s%s  card \"%s\"  bus %s\n", d.path.c_str(), d.okkhi ? "[okkhi] " : "",
      d.video_capture ? "video" : "", d.metadata_capture ? "metadata" : "", d.card.c_str(),
      d.bus.c_str());
    for (const auto & l : d.by_id) {
      std::printf("    %s\n", l.c_str());
    }
    if (d.okkhi) {
      ++n;
      for (const auto & m : d.modes) {
        std::printf("    mode %s\n", m.c_str());
      }
    }
  }
  std::printf("%d okkhi stereo device(s)\n", n);
  std::printf("GPU depth compiled in: %s\n", okkhi::DepthEngine::compiledWithCuda() ? "yes" : "no");
  std::printf("controls:");
  for (const auto & c : okkhi::Camera::controlNames()) {
    std::printf(" %s", c.c_str());
  }
  std::printf("\n");
  if (argc == 3) {
    try {
      okkhi::StereoCalibration c;
      c.left = okkhi::loadCalibration(argv[1]);
      c.right = okkhi::loadCalibration(argv[2]);
      const auto g = okkhi::stereoGeometry(c, 20.0f);
      std::printf(
        "calibration %ux%u per eye, %s, rectified fx %.2f fy %.2f cx %.2f cy %.2f, "
        "baseline %.2f mm, cx_l - cx_r %.3f px\n", c.left.width, c.left.height,
        c.left.distortion_model.c_str(), g.fx, g.fy, g.cx, g.cy, g.baseline * 1e3, g.delta_cx);
      for (int d : {64, 128, 256}) {
        std::printf("  disparity %d: minimum range %.2f m\n", d, g.fx * g.baseline / (d - 1));
      }
    } catch (const std::exception & e) {
      std::fprintf(stderr, "calibration: %s\n", e.what());
      return 1;
    }
  }
  return 0;
}

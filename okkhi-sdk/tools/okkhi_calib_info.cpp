// okkhi-calib-info: print the intrinsics of a stereo calibration.
//
//   okkhi-calib-info [DIR]     DIR holds left_1280x720.yaml and right_1280x720.yaml
//                              (default: $OKKHI_CALIB_DIR, else share/okkhi/config/calib
//                              of the sourced ROS workspace)
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

#include "okkhi_sdk/calibration.hpp"

int main(int argc, char ** argv)
{
  std::string dir;
  if (argc > 1) {
    dir = argv[1];
    if (dir == "-h" || dir == "--help") {
      std::printf("okkhi-calib-info [DIR]: print the intrinsics of DIR/{left,right}_1280x720.yaml\n");
      return 0;
    }
  } else if (const char * e = std::getenv("OKKHI_CALIB_DIR")) {
    dir = e;
  } else if (const char * pp = std::getenv("AMENT_PREFIX_PATH")) {
    // first prefix with share/okkhi/config/calib, symlinks resolved
    const std::string all = pp;
    size_t a = 0;
    while (dir.empty()) {
      const size_t b = all.find(':', a);
      const std::string pre = all.substr(a, b == std::string::npos ? std::string::npos : b - a);
      std::error_code ec;
      const std::filesystem::path f = std::filesystem::path(pre) / "share/okkhi/config/calib";
      if (!pre.empty() && std::filesystem::is_directory(f, ec)) {
        dir = std::filesystem::canonical(f, ec).string();
      }
      if (b == std::string::npos) {
        break;
      }
      a = b + 1;
    }
  }
  if (dir.empty()) {
    std::fprintf(stderr, "okkhi-calib-info: no calibration dir (pass DIR, set OKKHI_CALIB_DIR "
      "or source the okkhi workspace)\n");
    return 1;
  }
  try {
    okkhi::StereoCalibration c;
    c.left = okkhi::loadCalibration(dir + "/left_1280x720.yaml");
    c.right = okkhi::loadCalibration(dir + "/right_1280x720.yaml");
    std::printf("calibration: %s\n%s", dir.c_str(), okkhi::describeCalibration(c).c_str());
  } catch (const std::exception & e) {
    std::fprintf(stderr, "okkhi-calib-info: %s\n", e.what());
    return 1;
  }
  return 0;
}

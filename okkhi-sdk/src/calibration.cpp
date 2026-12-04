#include "okkhi_sdk/calibration.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace okkhi
{

namespace
{
std::vector<double> matrix(const YAML::Node & root, const char * key, size_t rows, size_t cols)
{
  const YAML::Node m = root[key];
  if (!m || !m["data"]) {
    throw std::runtime_error(std::string("missing ") + key);
  }
  if (rows && (m["rows"].as<size_t>() != rows || m["cols"].as<size_t>() != cols)) {
    throw std::runtime_error(
            std::string(key) + " must be " + std::to_string(rows) + "x" + std::to_string(cols));
  }
  auto v = m["data"].as<std::vector<double>>();
  if (rows && v.size() != rows * cols) {
    throw std::runtime_error(std::string(key) + " has the wrong number of values");
  }
  return v;
}
}  // namespace

CameraCalibration loadCalibration(const std::string & path_in)
{
  std::string path = path_in;
  if (path.rfind("file://", 0) == 0) {
    path = path.substr(7);
  }
  if (!path.empty() && path[0] == '~') {
    const char * home = std::getenv("HOME");
    path = std::string(home ? home : "") + path.substr(1);
  }
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception & e) {
    throw std::runtime_error("cannot read calibration " + path + ": " + e.what());
  }
  CameraCalibration c;
  try {
    c.name = root["camera_name"] ? root["camera_name"].as<std::string>() : "";
    c.width = root["image_width"].as<uint32_t>();
    c.height = root["image_height"].as<uint32_t>();
    c.distortion_model = root["distortion_model"].as<std::string>();
    c.d = matrix(root, "distortion_coefficients", 0, 0);
    const auto k = matrix(root, "camera_matrix", 3, 3);
    const auto r = matrix(root, "rectification_matrix", 3, 3);
    const auto p = matrix(root, "projection_matrix", 3, 4);
    std::copy(k.begin(), k.end(), c.k.begin());
    std::copy(r.begin(), r.end(), c.r.begin());
    std::copy(p.begin(), p.end(), c.p.begin());
  } catch (const YAML::Exception & e) {
    throw std::runtime_error("malformed calibration " + path + ": " + e.what());
  }
  return c;
}

std::string describeCalibration(const StereoCalibration & c)
{
  std::ostringstream o;
  char b[256];
  constexpr double kDeg = 57.29577951308232;
  auto eye = [&](const char * name, const CameraCalibration & e) {
      std::snprintf(b, sizeof(b), "%s eye (%ux%u, %s)\n", name, e.width, e.height,
        e.distortion_model.c_str());
      o << b;
      std::snprintf(b, sizeof(b), "  raw K   fx %.3f  fy %.3f  cx %.3f  cy %.3f  (px)\n",
        e.k[0], e.k[4], e.k[2], e.k[5]);
      o << b;
      o << "  D      ";
      for (double v : e.d) {
        std::snprintf(b, sizeof(b), " %+.6f", v);
        o << b;
      }
      o << "\n";
      // R as rotation angle about its axis (rectifying rotation size).
      const double tr = e.r[0] + e.r[4] + e.r[8];
      const double ang = std::acos(std::fmax(-1.0, std::fmin(1.0, (tr - 1.0) / 2.0))) * kDeg;
      std::snprintf(b, sizeof(b), "  R       rotation %.3f deg\n", ang);
      o << b;
      std::snprintf(b, sizeof(b), "  rect P  fx %.3f  fy %.3f  cx %.3f  cy %.3f  Tx %.4f\n",
        e.p[0], e.p[5], e.p[2], e.p[6], e.p[3]);
      o << b;
    };
  eye("left", c.left);
  eye("right", c.right);
  const double B = c.baseline(), fx = c.left.p[0];
  std::snprintf(b, sizeof(b), "stereo\n  baseline %.2f mm   fx*B %.2f px*m\n", B * 1e3, fx * B);
  o << b;
  if (fx > 0 && c.left.width > 0) {
    const double hf = 2 * std::atan(c.left.width / (2 * fx)) * kDeg;
    const double vf = 2 * std::atan(c.left.height / (2 * c.left.p[5])) * kDeg;
    std::snprintf(b, sizeof(b), "  rectified FOV %.1f x %.1f deg\n", hf, vf);
    o << b;
    std::snprintf(b, sizeof(b), "  min range %.2f m (128 disparities), %.2f m (256)\n",
      fx * B / 127, fx * B / 255);
    o << b;
  }
  return o.str();
}

}  // namespace okkhi

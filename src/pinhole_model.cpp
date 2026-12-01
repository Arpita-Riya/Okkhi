#include "okkhi/pinhole_model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace okkhi
{

namespace
{
using M3 = std::array<double, 9>;

M3 mul(const M3 & a, const M3 & b)
{
  M3 c{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        c[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
      }
    }
  }
  return c;
}

M3 transpose(const M3 & a)
{
  return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

M3 inverse(const M3 & m)
{
  const double det =
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6]);
  if (std::fabs(det) < 1e-12) {
    throw std::invalid_argument("singular 3x3 matrix in CameraInfo");
  }
  const double id = 1.0 / det;
  return {
    (m[4] * m[8] - m[5] * m[7]) * id, (m[2] * m[7] - m[1] * m[8]) * id,
    (m[1] * m[5] - m[2] * m[4]) * id,
    (m[5] * m[6] - m[3] * m[8]) * id, (m[0] * m[8] - m[2] * m[6]) * id,
    (m[2] * m[3] - m[0] * m[5]) * id,
    (m[3] * m[7] - m[4] * m[6]) * id, (m[1] * m[6] - m[0] * m[7]) * id,
    (m[0] * m[4] - m[1] * m[3]) * id};
}
}  // namespace

PinholeModel::PinholeModel(const sensor_msgs::msg::CameraInfo & info)
: width_(static_cast<int>(info.width)), height_(static_cast<int>(info.height))
{
  for (int i = 0; i < 9; ++i) {
    K_[i] = info.k[i];
    R_[i] = info.r[i];
  }
  for (int i = 0; i < 12; ++i) {
    P_[i] = info.p[i];
  }
  if (K_[0] == 0.0 || P_[0] == 0.0 || width_ <= 0 || height_ <= 0) {
    throw std::invalid_argument("CameraInfo is uncalibrated (K or P is zero)");
  }
  const auto & d = info.d;
  if (info.distortion_model == "rational_polynomial") {
    if (d.size() != 8) {
      throw std::invalid_argument("rational_polynomial needs 8 D values");
    }
  } else if (info.distortion_model == "plumb_bob") {
    if (d.size() != 5) {
      throw std::invalid_argument("plumb_bob needs 5 D values");
    }
  } else {
    throw std::invalid_argument("unsupported distortion model: " + info.distortion_model);
  }
  for (size_t i = 0; i < d.size(); ++i) {
    D_[i] = d[i];
  }
  const M3 P3 = {P_[0], P_[1], P_[2], P_[4], P_[5], P_[6], P_[8], P_[9], P_[10]};
  Rt_Pinv_ = mul(transpose(R_), inverse(P3));
  buildTable();  // at construction, so the first frame pays no ~70 ms spike
}

Point2 PinholeModel::distort(Point2 n) const
{
  const double x = n.x, y = n.y;
  const double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
  const double radial = (1.0 + D_[0] * r2 + D_[1] * r4 + D_[4] * r6) /
    (1.0 + D_[5] * r2 + D_[6] * r4 + D_[7] * r6);
  const double p1 = D_[2], p2 = D_[3];
  return {
    x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
    y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y};
}

bool PinholeModel::undistort(Point2 d, Point2 * n) const
{
  // Gauss-Newton on distort(n) = d with a numeric Jacobian, from n = d.
  Point2 cur = d;
  for (int it = 0; it < 50; ++it) {
    const Point2 f = distort(cur);
    const double ex = f.x - d.x, ey = f.y - d.y;
    if (ex * ex + ey * ey < 1e-24) {
      *n = cur;
      return true;
    }
    const double h = 1e-7;
    const Point2 fx = distort({cur.x + h, cur.y});
    const Point2 fy = distort({cur.x, cur.y + h});
    const double a = (fx.x - f.x) / h, b = (fy.x - f.x) / h;
    const double c = (fx.y - f.y) / h, e = (fy.y - f.y) / h;
    const double det = a * e - b * c;
    if (!(std::fabs(det) > 1e-12)) {
      return false;  // fold-over: distortion not invertible here
    }
    cur.x -= (e * ex - b * ey) / det;
    cur.y -= (-c * ex + a * ey) / det;
  }
  const Point2 f = distort(cur);
  if (std::hypot(f.x - d.x, f.y - d.y) < 1e-10) {
    *n = cur;
    return true;
  }
  return false;
}

bool PinholeModel::rectifyPoint(Point2 raw, Point2 * rect) const
{
  // raw pixel -> normalised distorted (inverse K; K is upper triangular)
  const double yd = (raw.y - K_[5]) / K_[4];
  const double xd = (raw.x - K_[2] - K_[1] * yd) / K_[0];
  Point2 n;
  if (!undistort({xd, yd}, &n)) {
    return false;
  }
  // rotate into the rectified frame, project with P's 3x3 part
  const double X = R_[0] * n.x + R_[1] * n.y + R_[2];
  const double Y = R_[3] * n.x + R_[4] * n.y + R_[5];
  const double Z = R_[6] * n.x + R_[7] * n.y + R_[8];
  const double u = P_[0] * X + P_[1] * Y + P_[2] * Z;
  const double v = P_[4] * X + P_[5] * Y + P_[6] * Z;
  const double w = P_[8] * X + P_[9] * Y + P_[10] * Z;
  rect->x = u / w;
  rect->y = v / w;
  return true;
}

Point2 PinholeModel::unrectifyPoint(Point2 rect) const
{
  const auto & m = Rt_Pinv_;
  const double X = m[0] * rect.x + m[1] * rect.y + m[2];
  const double Y = m[3] * rect.x + m[4] * rect.y + m[5];
  const double W = m[6] * rect.x + m[7] * rect.y + m[8];
  const Point2 d = distort({X / W, Y / W});
  return {K_[0] * d.x + K_[1] * d.y + K_[2], K_[4] * d.y + K_[5]};
}

Point2 PinholeModel::project3dToPixel(Point3 p) const
{
  const double u = P_[0] * p.x + P_[1] * p.y + P_[2] * p.z + P_[3];
  const double v = P_[4] * p.x + P_[5] * p.y + P_[6] * p.z + P_[7];
  const double w = P_[8] * p.x + P_[9] * p.y + P_[10] * p.z + P_[11];
  return {u / w, v / w};
}

Point3 PinholeModel::projectPixelTo3dRay(Point2 rect) const
{
  // Ray (z = 1) from THIS camera's optical centre in its rectified frame.
  // P's Tx = -fx * baseline only moves the centre, so it does not enter:
  // u = fx * (X - B) / Z + cx for the right camera.
  const double fx = P_[0], fy = P_[5], cx = P_[2], cy = P_[6];
  return {(rect.x - cx) / fx, (rect.y - cy) / fy, 1.0};
}

void PinholeModel::rectifyMap(std::vector<float> * map_x, std::vector<float> * map_y) const
{
  map_x->resize(static_cast<size_t>(width_) * height_);
  map_y->resize(map_x->size());
  for (int v = 0; v < height_; ++v) {
    for (int u = 0; u < width_; ++u) {
      const Point2 s = unrectifyPoint({static_cast<double>(u), static_cast<double>(v)});
      (*map_x)[static_cast<size_t>(v) * width_ + u] = static_cast<float>(s.x);
      (*map_y)[static_cast<size_t>(v) * width_ + u] = static_cast<float>(s.y);
    }
  }
}

void PinholeModel::buildTable() const
{
  table_.resize(static_cast<size_t>(width_) * height_);
  for (int v = 0; v < height_; ++v) {
    for (int u = 0; u < width_; ++u) {
      const Point2 s = unrectifyPoint({static_cast<double>(u), static_cast<double>(v)});
      Tap & t = table_[static_cast<size_t>(v) * width_ + u];
      if (!(s.x >= 0.0 && s.y >= 0.0 && s.x <= width_ - 1 && s.y <= height_ - 1)) {
        t = {kInvalid, 0, 0};
        continue;
      }
      const auto ix = static_cast<int64_t>(std::lround(s.x * 256.0));
      const auto iy = static_cast<int64_t>(std::lround(s.y * 256.0));
      const int x0 = static_cast<int>(ix >> 8), y0 = static_cast<int>(iy >> 8);
      t.idx = static_cast<uint32_t>(y0 * width_ + x0);
      t.wx = static_cast<uint16_t>(ix & 255);
      t.wy = static_cast<uint16_t>(iy & 255);
      if (x0 >= width_ - 1) {t.wx = 0;}  // right edge: no column to the right
      if (y0 >= height_ - 1) {t.wy = 0;}
    }
  }
}

void PinholeModel::rectifyImage(const uint8_t * src, uint8_t * dst) const
{
  if (table_.empty()) {
    buildTable();
  }
  const size_t row = static_cast<size_t>(width_) * 3;
  const size_t n = table_.size();
  for (size_t i = 0; i < n; ++i) {
    const Tap t = table_[i];
    uint8_t * o = dst + i * 3;
    if (t.idx == kInvalid) {
      o[0] = o[1] = o[2] = 0;
      continue;
    }
    const uint8_t * p00 = src + static_cast<size_t>(t.idx) * 3;
    const uint8_t * p01 = t.wx ? p00 + 3 : p00;
    const uint8_t * p10 = t.wy ? p00 + row : p00;
    const uint8_t * p11 = t.wy ? p01 + row : p01;
    const uint32_t ax = 256 - t.wx, ay = 256 - t.wy;
    for (int c = 0; c < 3; ++c) {
      const uint32_t top = p00[c] * ax + p01[c] * t.wx;
      const uint32_t bot = p10[c] * ax + p11[c] * t.wx;
      o[c] = static_cast<uint8_t>((top * ay + bot * t.wy + 32768) >> 16);
    }
  }
}

}  // namespace okkhi

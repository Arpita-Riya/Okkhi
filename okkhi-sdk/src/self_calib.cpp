// okkhi self-calibration (row offset). See include/okkhi_sdk/self_calib.hpp.
#include "okkhi_sdk/self_calib.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace okkhi
{
namespace
{

constexpr int kSearchY = 8;   // px, integer row search each way

struct Gray
{
  int w{0}, h{0};
  std::vector<float> px;
  float at(int x, int y) const {return px[static_cast<size_t>(y) * w + x];}
  // Bilinear; caller keeps (x, y) inside [0, w-1) x [0, h-1).
  float sample(float x, float y) const
  {
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const float fx = x - x0, fy = y - y0;
    const float * p = px.data() + static_cast<size_t>(y0) * w + x0;
    const float top = p[0] + fx * (p[1] - p[0]);
    const float bot = p[w] + fx * (p[w + 1] - p[w]);
    return top + fy * (bot - top);
  }
};

Gray to_gray(const Image & im)
{
  if (im.empty() || (im.channels != 1 && im.channels != 3)) {
    throw std::invalid_argument("SelfCalibrator: expected mono8 or bgr8 image");
  }
  Gray g;
  g.w = im.width;
  g.h = im.height;
  const size_t n = static_cast<size_t>(g.w) * g.h;
  g.px.resize(n);
  if (im.channels == 1) {
    for (size_t i = 0; i < n; ++i) {
      g.px[i] = im.data[i];
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      const uint8_t * p = im.data.data() + 3 * i;
      g.px[i] = 0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2];
    }
  }
  return g;
}

// Zero-mean, unit-norm copy of a patch; false if it is flat.
bool normalise(std::vector<float> * p)
{
  double s = 0, s2 = 0;
  for (float v : *p) {
    s += v;
    s2 += static_cast<double>(v) * v;
  }
  const double n = static_cast<double>(p->size());
  const double mean = s / n;
  const double var = s2 / n - mean * mean;
  if (var < 1.0) {
    return false;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(var * n));
  for (float & v : *p) {
    v = static_cast<float>((v - mean) * inv);
  }
  return true;
}

}  // namespace

SelfCalibrator::SelfCalibrator() = default;
SelfCalibrator::SelfCalibrator(const Params & p)
: p_(p) {}

void SelfCalibrator::reset()
{
  pts_.clear();
  border_ = 0;
  textured_ = 0;
}

int SelfCalibrator::addFrame(
  const Image & left_rect, const Image & right_rect, const std::vector<float> & disparity)
{
  const Gray L = to_gray(left_rect), R = to_gray(right_rect);
  if (L.w != R.w || L.h != R.h || disparity.size() != L.px.size()) {
    throw std::invalid_argument("SelfCalibrator: image and disparity sizes differ");
  }
  const int w = L.w, h = L.h, r = p_.patch_radius;
  const int side = 2 * r + 1, n = side * side;
  const float cu = 0.5f * (w - 1), cv = 0.5f * (h - 1);
  const int sy = kSearchY;
  const int margin = r + sy + 3;   // patch + search + LK travel
  int added = 0;
  std::vector<float> T(n), I(n), gx(n), gy(n);

  for (int v = margin; v < h - margin; v += p_.grid_step) {
    for (int u = margin; u < w - margin; u += p_.grid_step) {
      // Shi-Tomasi: both gradient directions needed (rows from vertical
      // texture, columns from horizontal).
      double sxx = 0, syy = 0, sxy = 0;
      for (int j = -r; j <= r; ++j) {
        for (int i = -r; i <= r; ++i) {
          const float dx = 0.5f * (L.at(u + i + 1, v + j) - L.at(u + i - 1, v + j));
          const float dy = 0.5f * (L.at(u + i, v + j + 1) - L.at(u + i, v + j - 1));
          sxx += dx * dx;
          syy += dy * dy;
          sxy += dx * dy;
        }
      }
      sxx /= n;
      syy /= n;
      sxy /= n;
      const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
      const double lmin = 0.5 * (tr - std::sqrt(std::max(tr * tr - 4 * det, 0.0)));
      if (lmin < p_.min_eigen) {
        continue;
      }
      ++textured_;
      // SGM disparity prior: median of the valid 5x5 neighbourhood.
      std::array<float, 25> win{};
      int nw = 0;
      for (int j = -2; j <= 2; ++j) {
        for (int i = -2; i <= 2; ++i) {
          const float d = disparity[static_cast<size_t>(v + j) * w + u + i];
          if (d >= 0.0f) {
            win[nw++] = d;
          }
        }
      }
      if (nw < 13) {
        continue;
      }
      std::nth_element(win.begin(), win.begin() + nw / 2, win.begin() + nw);
      const float d0 = win[nw / 2];
      const int xr = static_cast<int>(std::lround(u - d0));
      if (xr - margin < 0 || xr + margin >= w) {
        continue;
      }
      for (int j = -r, k = 0; j <= r; ++j) {
        for (int i = -r; i <= r; ++i, ++k) {
          T[k] = L.at(u + i, v + j);
        }
      }
      if (!normalise(&T)) {
        continue;
      }
      // Integer search: dx in [-2, 2] (disparity offset and SGM error),
      // dy in [-kSearchY, kSearchY]: wide, so a large mount shift is
      // measured (and refused as "recalibrate") rather than missed.
      float best = -2.0f;
      int bx = 0, by = 0;
      for (int ey = -sy; ey <= sy; ++ey) {
        for (int ex = -2; ex <= 2; ++ex) {
          for (int j = -r, k = 0; j <= r; ++j) {
            for (int i = -r; i <= r; ++i, ++k) {
              I[k] = R.at(xr + ex + i, v + ey + j);
            }
          }
          if (!normalise(&I)) {
            continue;
          }
          float c = 0;
          for (int k = 0; k < n; ++k) {
            c += T[k] * I[k];
          }
          if (c > best) {
            best = c;
            bx = ex;
            by = ey;
          }
        }
      }
      if (best < 0.8f || std::abs(bx) == 2) {
        continue;   // weak match, or the disparity prior is off
      }
      if (std::abs(by) == sy) {
        ++border_;  // offset at or beyond the search range
        continue;
      }
      // Lucas-Kanade (translation) on normalised patches, from the peak.
      float px = static_cast<float>(xr + bx), py = static_cast<float>(v + by);
      bool converged = false;
      float ncc = 0;
      for (int it = 0; it < 20; ++it) {
        for (int j = -r, k = 0; j <= r; ++j) {
          for (int i = -r; i <= r; ++i, ++k) {
            const float x = px + i, y = py + j;
            I[k] = R.sample(x, y);
            gx[k] = R.sample(x + 0.5f, y) - R.sample(x - 0.5f, y);
            gy[k] = R.sample(x, y + 0.5f) - R.sample(x, y - 0.5f);
          }
        }
        // Normalise I and scale its gradients the same way.
        double s = 0, s2 = 0;
        for (float val : I) {
          s += val;
          s2 += static_cast<double>(val) * val;
        }
        const double mean = s / n, var = s2 / n - mean * mean;
        if (var < 1.0) {
          break;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var * n));
        double a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
        ncc = 0;
        for (int k = 0; k < n; ++k) {
          const float in = static_cast<float>((I[k] - mean) * inv);
          const float gxx = gx[k] * inv, gyy = gy[k] * inv;
          const float e = T[k] - in;
          ncc += T[k] * in;
          a11 += gxx * gxx;
          a12 += gxx * gyy;
          a22 += gyy * gyy;
          b1 += gxx * e;
          b2 += gyy * e;
        }
        const double det2 = a11 * a22 - a12 * a12;
        if (det2 <= 1e-12) {
          break;
        }
        const float sx = static_cast<float>((a22 * b1 - a12 * b2) / det2);
        const float sy = static_cast<float>((a11 * b2 - a12 * b1) / det2);
        px += sx;
        py += sy;
        if (std::abs(px - (xr + bx)) > 1.5f || std::abs(py - (v + by)) > 1.5f ||
          px - r - 1 < 0 || px + r + 2 >= w || py - r - 1 < 0 || py + r + 2 >= h)
        {
          break;
        }
        if (std::abs(sx) < 1e-3f && std::abs(sy) < 1e-3f) {
          converged = true;
          break;
        }
      }
      if (!converged || ncc < 0.9f) {
        continue;
      }
      pts_.push_back({(u - cu) / cu, (v - cv) / cv, py - v});
      ++added;
    }
  }
  return added;
}

RowCorrection SelfCalibrator::solve() const
{
  RowCorrection rc;
  rc.points = static_cast<int>(pts_.size());
  int cells[9] = {};
  for (const auto & p : pts_) {
    const int cx = std::min(2, static_cast<int>((p.un + 1.0f) * 1.5f));
    const int cy = std::min(2, static_cast<int>((p.vn + 1.0f) * 1.5f));
    ++cells[cy * 3 + cx];
  }
  for (int c : cells) {
    rc.cells_covered += c >= p_.min_cell_points ? 1 : 0;
  }
  char buf[256];
  if (border_ >= p_.min_points / 2 && border_ > rc.points) {
    std::snprintf(buf, sizeof(buf), "row offset beyond %d px at %d points: the mount has moved, "
      "recalibrate", kSearchY, border_);
    rc.reason = buf;
    return rc;
  }
  // Real scenes match 60..90 % of their textured points (saved pairs,
  // 2026-12-03). Under 10 %: the eyes no longer line up.
  if (textured_ >= p_.min_points && rc.points < textured_ / 10) {
    std::snprintf(buf, sizeof(buf), "textured scene (%d points) but only %d match between the "
      "eyes: rows misaligned beyond %d px or wrong calibration (or the scene moved); "
      "if it repeats, recalibrate", textured_, rc.points, kSearchY);
    rc.reason = buf;
    return rc;
  }
  if (rc.points < p_.min_points) {
    std::snprintf(buf, sizeof(buf), "too few textured points (%d of %d): point the camera at a "
      "detailed scene", rc.points, p_.min_points);
    rc.reason = buf;
    return rc;
  }
  if (rc.cells_covered < p_.min_cells) {
    std::snprintf(buf, sizeof(buf), "texture covers %d of 9 image regions (need %d): use a "
      "scene detailed across the whole view", rc.cells_covered, p_.min_cells);
    rc.reason = buf;
    return rc;
  }
  double ss = 0;
  for (const auto & p : pts_) {
    ss += p.dy * p.dy;
  }
  rc.rms_before = static_cast<float>(std::sqrt(ss / pts_.size()));

  // Least squares dy = a + b un + c vn, trimming outliers (3 x robust sd).
  std::vector<char> keep(pts_.size(), 1);
  double q[3] = {0, 0, 0};
  for (int iter = 0; iter < 4; ++iter) {
    double A[3][3] = {}, B[3] = {};
    for (size_t i = 0; i < pts_.size(); ++i) {
      if (!keep[i]) {
        continue;
      }
      const double x[3] = {1.0, pts_[i].un, pts_[i].vn};
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          A[r][c] += x[r] * x[c];
        }
        B[r] += x[r] * pts_[i].dy;
      }
    }
    // 3x3 solve (Cramer).
    auto det3 = [](double m[3][3]) {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
      };
    const double D = det3(A);
    if (std::abs(D) < 1e-9) {
      rc.reason = "degenerate point layout";
      return rc;
    }
    for (int k = 0; k < 3; ++k) {
      double M[3][3];
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          M[r][c] = c == k ? B[r] : A[r][c];
        }
      }
      q[k] = det3(M) / D;
    }
    std::vector<float> res;
    for (const auto & p : pts_) {
      res.push_back(std::abs(static_cast<float>(p.dy - (q[0] + q[1] * p.un + q[2] * p.vn))));
    }
    std::vector<float> tmp = res;
    std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
    const float lim = std::max(3.0f * 1.4826f * tmp[tmp.size() / 2], 0.05f);
    for (size_t i = 0; i < res.size(); ++i) {
      keep[i] = res[i] <= lim;
    }
  }
  rc.a = static_cast<float>(q[0]);
  rc.b = static_cast<float>(q[1]);
  rc.c = static_cast<float>(q[2]);
  double sr = 0;
  int nk = 0;
  for (size_t i = 0; i < pts_.size(); ++i) {
    if (keep[i]) {
      const double e = pts_[i].dy - (q[0] + q[1] * pts_[i].un + q[2] * pts_[i].vn);
      sr += e * e;
      ++nk;
    }
  }
  rc.points = nk;
  rc.rms_after = static_cast<float>(std::sqrt(sr / std::max(nk, 1)));
  for (float su : {-1.0f, 1.0f}) {
    for (float sv : {-1.0f, 1.0f}) {
      rc.max_abs = std::max(rc.max_abs, std::abs(rc.a + rc.b * su + rc.c * sv));
    }
  }
  if (rc.max_abs > p_.max_offset) {
    std::snprintf(buf, sizeof(buf), "row offset up to %.2f px (limit %.1f): the mount has "
      "moved, recalibrate", rc.max_abs, p_.max_offset);
    rc.reason = buf;
    return rc;
  }
  if (rc.rms_after > p_.max_rms_after) {
    std::snprintf(buf, sizeof(buf), "fit residual %.2f px (limit %.2f): scene not usable "
      "(motion blur, repetitive texture?)", rc.rms_after, p_.max_rms_after);
    rc.reason = buf;
    return rc;
  }
  rc.ok = true;
  std::snprintf(buf, sizeof(buf), "dy = %+.3f %+.3f un %+.3f vn px from %d points, rms %.3f -> "
    "%.3f px", rc.a, rc.b, rc.c, nk, rc.rms_before, rc.rms_after);
  rc.reason = buf;
  return rc;
}

}  // namespace okkhi

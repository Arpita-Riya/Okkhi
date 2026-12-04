// okkhi self-calibration: measures the vertical (row) misalignment of the
// rectified pair from ordinary scene texture, no board needed.
//
// A small mount shift after calibration shows up mostly as a row offset
// between the rectified eyes, which SGM (matching along rows only) turns
// into lost and biased depth. SelfCalibrator measures it:
//   - picks well-textured points (Shi-Tomasi) in the left rectified image,
//   - finds each in the right image starting from the SGM disparity and
//     refines (x, y) to ~0.02 px with Lucas-Kanade on a 21x21 patch,
//   - fits dy = a + b * un + c * vn (un, vn in [-1, 1]) robustly.
// Apply the result with DepthEngine::setRowCorrection(a, b, c).
//
// It corrects rows only. A horizontal (disparity) bias cannot be seen from
// the scene without a known distance; that stays DepthParams::
// disparity_offset. Nothing is written to the calibration files: a large
// offset means recalibrate, and solve() refuses it.
#ifndef OKKHI_SDK__SELF_CALIB_HPP_
#define OKKHI_SDK__SELF_CALIB_HPP_

#include <string>
#include <vector>

#include "okkhi_sdk/types.hpp"

namespace okkhi
{

struct RowCorrection
{
  bool ok{false};
  std::string reason;          // why it was refused, or a summary when ok
  float a{0.0f}, b{0.0f}, c{0.0f};   // dy = a + b * un + c * vn, px
  int points{0};               // inliers used
  int cells_covered{0};        // of 9 (3 x 3 image grid) with enough points
  float rms_before{0.0f};      // rms of the measured dy, px
  float rms_after{0.0f};       // rms of dy - fit, px
  float max_abs{0.0f};         // largest |fit| at the image corners, px
};

class SelfCalibrator
{
public:
  struct Params
  {
    int grid_step{24};          // candidate spacing, px
    int patch_radius{10};       // 21 x 21 patch
    float min_eigen{60.0f};     // Shi-Tomasi threshold (grey levels^2, mean)
    int min_points{150};
    int min_cells{7};           // of 9, each with >= min_cell_points
    int min_cell_points{8};
    float max_offset{2.0f};     // px; beyond this: refuse, recalibrate
    float max_rms_after{0.35f}; // px; worse fit = scene not usable
  };

  SelfCalibrator();
  explicit SelfCalibrator(const Params & p);

  // left_rect, right_rect: rectified bgr8 or mono8 eyes, same size, from the
  // CALIBRATED maps (not already corrected). disparity: px, -1 invalid,
  // registered to left_rect (DepthOutput::disparity). Returns the number of
  // points measured in this frame.
  int addFrame(const Image & left_rect, const Image & right_rect,
    const std::vector<float> & disparity);
  RowCorrection solve() const;
  void reset();
  int points() const {return static_cast<int>(pts_.size());}
  int textured() const {return textured_;}   // candidates with enough texture
  int border() const {return border_;}       // matches beyond the row search

  struct Point {float un, vn, dy;};
  const std::vector<Point> & samples() const {return pts_;}

private:
  Params p_;
  std::vector<Point> pts_;
  int border_{0};   // strong matches whose row peak hit the search limit
  int textured_{0};  // candidates that passed the texture test
};

}  // namespace okkhi

#endif  // OKKHI_SDK__SELF_CALIB_HPP_

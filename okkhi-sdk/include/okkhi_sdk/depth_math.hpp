// okkhi stereo depth math, shared by the CUDA kernels and the CPU unit tests.
//
// Rectified stereo (left = reference, ROS/OpenCV convention): a scene point
// at left column u_l appears in the right image at u_r = u_l - d, with
// disparity d > 0. With the rectified left projection P_l (fx, fy, cx, cy)
// and the right P_r (same fx, Tx = -fx * B, cx_r):
//   Z = fx * B / (d - (cx_l - cx_r))
//   X = (u - cx_l) / fx * Z,  Y = (v - cy) / fy * Z
// in the left rectified optical frame (z forward, x right, y down).
#ifndef OKKHI_SDK__DEPTH_MATH_HPP_
#define OKKHI_SDK__DEPTH_MATH_HPP_

#ifdef __CUDACC__
#define OKKHI_HD __host__ __device__
#else
#define OKKHI_HD
#endif

namespace okkhi
{

struct StereoGeometry
{
  float fx, fy, cx, cy;  // left rectified projection (P_l)
  float baseline;        // metres, -Tx_r / fx from the right P
  float delta_cx;        // cx_l - cx_r (0 for zero-disparity rectification)
  float max_depth;       // metres; farther points are reported invalid
  // Measured disparity bias in pixels, subtracted before depth. okkhi:
  // 1.06 px at 0.73 m after the 2026-12-03 19:10 extrinsics refit (1.44 px
  // before), measured live against a ChArUco board pose. Cause not fully
  // resolved; re-measure after any recalibration (okkhi.yaml).
  float disparity_offset{0.0f};
};

// Depth (metres) for a disparity in pixels, or a negative value if the
// disparity is not usable (non-positive after the cx correction, or the
// depth exceeds max_depth).
OKKHI_HD inline float disparityToDepth(const StereoGeometry & g, float d)
{
  const float dd = d - g.delta_cx - g.disparity_offset;
  if (!(dd > 0.0f)) {
    return -1.0f;
  }
  const float z = g.fx * g.baseline / dd;
  return z <= g.max_depth ? z : -1.0f;
}

// Back-project rectified left pixel (u, v) at depth z into the left
// rectified optical frame.
OKKHI_HD inline void pixelToPoint(
  const StereoGeometry & g, float u, float v, float z, float * x, float * y)
{
  *x = (u - g.cx) / g.fx * z;
  *y = (v - g.cy) / g.fy * z;
}

}  // namespace okkhi

#endif  // OKKHI_SDK__DEPTH_MATH_HPP_

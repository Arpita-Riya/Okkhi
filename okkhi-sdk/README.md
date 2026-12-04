# okkhi-sdk

C++ SDK (with Python bindings) for **okkhi**, the GXIVISION-LS1M02 USB stereo
camera: a ROS-free library (`libokkhi.so`) that the ROS 2 driver (`../okkhi`, `stereo_node`) wraps.

- Raw V4L2 capture (ioctl + mmap), no OpenCV, no ROS.
- UVC device-clock stamps: the frame start on the camera clock (PTS), mapped
  to host time through SCR. 0.016 ms stamp-interval SD measured live.
- MJPEG (libjpeg-turbo) and YUYV decode, split into left and right eyes.
- In-house rectification (`PinholeModel`, plumb_bob and rational_polynomial),
  matched against OpenCV to 0.0001 px.
- GPU depth (CUDA + vendored libSGM e4c669b): depth, disparity and an
  organised XYZRGB cloud. Optional: without nvcc the SDK builds without it.
- Tools: `okkhi-enumerate`, `okkhi-example`, `okkhi-viewer`.

## Build

```bash
cd ~/okkhi_ws && colcon build --symlink-install --packages-select okkhi-sdk   # plain CMake package
source install/setup.bash
```

Options: `-DOKKHI_SDK_CUDA=OFF` (no GPU depth), `-DOKKHI_SDK_PYTHON=OFF`,
`-DOKKHI_SDK_TESTS=OFF`. Needs libjpeg-turbo and yaml-cpp, plus CUDA 12.x
(defaults to `/usr/local/cuda-12.8`, sm_89) and pybind11 for the extras.

Use from CMake:

```cmake
find_package(okkhi-sdk REQUIRED)
target_link_libraries(my_app okkhi-sdk::okkhi)
```

## C++

```cpp
#include "okkhi_sdk/camera.hpp"

okkhi::Camera cam;
okkhi::InitParams ip;                      // defaults: 2560x720 MJPG @ 30
ip.left_calibration = "left_1280x720.yaml";
ip.right_calibration = "right_1280x720.yaml";
ip.controls = {{"auto_exposure", 1}, {"exposure_time_absolute", 300}};
if (cam.open(ip) != okkhi::Status::kOk) { /* see the log */ }

okkhi::Frame f;
okkhi::GrabParams gp;
gp.rectify_left = true;
gp.depth = true;                           // also: disparity, cloud
while (cam.grab(f, gp) == okkhi::Status::kOk) {
  // f.left, f.right, f.left_rect: BGR okkhi::Image
  // f.depth.depth: metres, NaN invalid; f.depth.cloud: x y z rgb
  // f.stamp_mono_ns / f.stamp_realtime_ns, f.stamp_source, f.frame_number
}
```

- `grab` returns the newest frame. A frame that is not taken before the next
  one arrives is dropped and counted (`stats().stale_dropped`), never queued.
- Call `open`, `grab` and `close` from one thread. `stats`, `setControl` and
  `getControl` may be called from any thread.
- `grab(..., depth = true)` runs depth on the calling thread: decode,
  rectification and depth together take about 31 ms, so a few frames per
  second drop at 30 fps. For full rate, grab images on one thread and run a
  `DepthEngine` on another, as `stereo_node` does.
- The capture thread reopens a lost device by itself; `grab` returns
  `kTimeout` meanwhile.
- `Camera::listDevices()`, `Camera::controlNames()`, `calibration()`.

`DepthEngine(calibration, DepthParams)` is usable on its own:
`compute(left_raw, right_raw, want_depth, want_disparity, want_cloud, &out)`.
Minimum range = fx * B / (disparity_size - 1): 0.64 m at 128, 0.32 m at 256.
`DepthParams::disparity_offset` (px, default 0; Python `disparity_offset=`)
is subtracted from every disparity before depth, and from the returned
disparity. Use it for a measured residual bias (cause on okkhi not fully
resolved). The okkhi unit measures
1.06 px after the 2026-12-03 extrinsics refit (1.44 px before); without it,
depth reads about 1.3% short at 1 m and 4% short at 3 m.

## Python

```python
import pyokkhi
cam = pyokkhi.Camera()
cam.open(left_calibration='left_1280x720.yaml',
         right_calibration='right_1280x720.yaml',
         controls=[('auto_exposure', 1), ('exposure_time_absolute', 300)])
f = cam.grab(rectify=True, depth=True, cloud=True)   # None on timeout
f.left        # (720, 1280, 3) uint8 BGR
f.depth       # (720, 1280) float32 metres, NaN invalid
f.cloud       # (360, 640, 4) float32 x y z rgb
cam.stats(); cam.calibration(); cam.depth_intrinsics()
cam.close()
```

Arrays own the SDK buffers (no copy). `grab` releases the GIL.

## Tools

```bash
okkhi-enumerate [left.yaml right.yaml]   # devices, modes, controls, calibration summary
okkhi-example --left L.yaml --right R.yaml --secs 10 [--depth] [--rect]
okkhi-viewer --left L.yaml --right R.yaml [--exposure 300]   # live L / R / depth
```

The device opens only once: stop the ROS driver before using the tools.


## Measured (2026-12-03, RTX 4050 Laptop)

| | result |
|---|---|
| `okkhi-example`, raw | 30 Hz after the 1 s clock warm-up; device PTS; stamp SD 0.016 ms; 0 metadata misses |
| `stereo_node` on the SDK | raw 30.0 Hz, 0 stale drops, frame start to subscriber 78 ms median (old node 84 ms); depth/disparity/points 30 Hz, 21.3 ms/frame, 117 ms; 53% CPU; exits 0.35 s after SIGINT |
| pyokkhi, inline depth + rect + cloud | about 29 Hz (8 of 210 frames dropped) |

## Layout

```
include/okkhi_sdk/  camera.hpp depth_engine.hpp calibration.hpp pinhole_model.hpp
                    mailbox.hpp depth_math.hpp types.hpp
src/                camera.cpp (V4L2, stamps, decode) depth_engine.cpp gpu_depth.cu
                    device_clock.hpp calibration.cpp pinhole_model.cpp
python/pyokkhi.cpp  tools/  third_party/libSGM, imgui (Apache-2.0)
```

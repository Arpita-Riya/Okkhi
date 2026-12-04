<div align="center">

<img src="assets/okkhi-logo-eye.svg" width="190" alt="okkhi logo: a stereo camera with an eye in each lens"/>

# okkhi

**Raw frames in. Metric 3D out. Thirty times a second.**

ROS 2 driver, C++/Python SDK and desktop GUI for the okkhi (GXIVISION-LS1M02) USB stereo
camera: raw V4L2 capture, GPU depth, point clouds and 3D object detection.

![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-ff69b4?style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-12.x-ff4fab?style=for-the-badge)
![no OpenCV](https://img.shields.io/badge/runtime-no%20OpenCV-ff8ac6?style=for-the-badge)
![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2a1c2b?style=for-the-badge)

[Quick start](#quick-start) ·
[Explorer](#okkhi-explorer) ·
[SDK](#sdk) ·
[ROS 2](#ros-2-driver) ·
[Range and accuracy](#range-and-accuracy)

</div>

---

## Where to start

| If you want to… | read |
|---|---|
| see live depth on screen within minutes | [okkhi Explorer](#okkhi-explorer) |
| publish depth and point clouds to a robot | [ROS 2 driver](#ros-2-driver) |
| integrate the camera into C++ or Python software | [SDK](#sdk) |
| work with a coloured 3D point cloud | [Point cloud](#point-cloud) |
| know how far and how accurately it measures | [Range and accuracy](#range-and-accuracy) |
| locate people and objects in 3D | [3D object detection](#3d-object-detection) |

## Overview

<p align="center"><img src="assets/okkhi-overview-dark.svg" width="900" alt="Pipeline: camera, V4L2 capture, decode, rectify, GPU depth, then depth and point cloud. The rectified image also goes to a TensorRT detector; detections plus depth give 3D objects."/></p>

- **Raw V4L2 capture.** No OpenCV at runtime. Both eyes come from one frame and share one
  timestamp, taken from the camera's own clock and mapped to host time.
- **GPU depth.** Semi-global matching (vendored [libSGM](https://github.com/fixstars/libSGM)) with
  speckle, confidence, temporal and hole-fill filters, and four presets.
- **Self-calibration.** Measures the vertical (row) misalignment of the live image and corrects it.
- **3D object detection.** Any YOLO-style ONNX model through TensorRT, placed in 3D with the depth
  map and tracked, so boxes stay steady instead of flickering.
- **Point cloud.** An organised, coloured XYZRGB cloud in metres, registered to the left image.
- **okkhi Explorer.** A desktop GUI for all of the above.

## Quick start

Requirements: Ubuntu 22.04, ROS 2 Humble, an NVIDIA GPU with CUDA 12.x.

```bash
sudo apt install libglfw3-dev libglew-dev ffmpeg   # the rest comes from rosdep
mkdir -p ~/okkhi_ws/src && cd ~/okkhi_ws/src
git clone https://github.com/Arpita-Riya/Okkhi.git
cd ~/okkhi_ws
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install
source install/setup.bash
okkhi-explorer
```

> [!TIP]
> `--symlink-install` lets you edit `okkhi/config/okkhi.yaml` and the calibration files in place,
> with no rebuild.

<details>
<summary><b>Build options and requirements</b></summary>

| CMake option (okkhi-sdk) | default | needs |
|---|---|---|
| `OKKHI_SDK_CUDA` | ON | CUDA 12.x (`/usr/local/cuda-12.8` is found automatically; otherwise set `CMAKE_CUDA_COMPILER`). Default architecture 89 (RTX 40 series); set `CMAKE_CUDA_ARCHITECTURES` for other GPUs. |
| `OKKHI_SDK_DETECT` | ON | TensorRT 10 (`nvinfer`, `nvonnxparser`). Disabled automatically if not found. |
| `OKKHI_SDK_EXPLORER` | ON | OpenGL 3.3, GLEW, GLFW. Disabled automatically if not found. |
| `OKKHI_SDK_PYTHON` | ON | pybind11. Disabled automatically if not found. |

Without CUDA the SDK still builds: capture, decoding and rectification work; depth is disabled.
Pass options with `colcon build --cmake-args -DOKKHI_SDK_DETECT=OFF`.

</details>

> [!NOTE]
> The camera can be opened by one program at a time. Stop the ROS driver before starting Explorer
> or the SDK tools, and vice versa.

## okkhi Explorer

```bash
okkhi-explorer [--detect] [--record] [--config okkhi.yaml] [--model my_model.onnx]
```

<details open>
<summary><b>Features</b></summary>

- **Views:** Left + Depth, Left, Right, Depth, Point cloud, Left + Right, Confidence.
- **Depth presets:** performance, quality, navigation, static. Every filter is adjustable.
- **Self-calibration:** *Measure* checks the row alignment of the live image and applies a
  correction when it is off by more than 0.15 px.
- **Objects:** detections with distance, size and a stable track ID per object.
- **Recording:** **F9** records the window to `~/Videos/okkhi/*.mp4` (requires `ffmpeg`).
- **Tools → Camera intrinsics:** K, distortion, rectified P, baseline, field of view and minimum
  range of the loaded calibration, with a Copy button.
- **Desktop entry:** `okkhi-sdk/tools/explorer/icon/install_desktop_entry.sh` adds okkhi Explorer
  to the application menu, icon included.

</details>

Settings changed in Explorer stay in Explorer; it never writes `okkhi.yaml`. User data
(models, saved calibrations, calibration backups) is kept in `~/.okkhi/`.

## SDK

A ROS-independent library (`libokkhi`) with Python bindings (`pyokkhi`). The ROS driver is a
thin wrapper around it.

<details open>
<summary><b>Python</b></summary>

```python
import pyokkhi
cam = pyokkhi.Camera()
cam.open(left_calibration='left_1280x720.yaml',
         right_calibration='right_1280x720.yaml')
f = cam.grab(rectify=True, depth=True, cloud=True)   # None on timeout
f.left     # (720, 1280, 3) uint8 BGR
f.depth    # (720, 1280) float32 metres, NaN where there is no depth
f.cloud    # (360, 640, 4) float32 x y z rgb
cam.close()
```

</details>

<details>
<summary><b>C++</b></summary>

```cpp
#include "okkhi_sdk/camera.hpp"

okkhi::Camera cam;
okkhi::InitParams ip;                       // 2560x720 MJPG @ 30
ip.left_calibration = "left_1280x720.yaml";
ip.right_calibration = "right_1280x720.yaml";
if (cam.open(ip) != okkhi::Status::kOk) { /* see the log */ }

okkhi::Frame f;
okkhi::GrabParams gp;
gp.rectify_left = true;
gp.depth = true;
while (cam.grab(f, gp) == okkhi::Status::kOk) {
  // f.left_rect (BGR), f.depth.depth (metres), f.depth.cloud, f.stamp_mono_ns
}
```

```cmake
find_package(okkhi-sdk REQUIRED)
target_link_libraries(my_app okkhi-sdk::okkhi)
```

Further detail in [`okkhi-sdk/README.md`](okkhi-sdk/README.md).

</details>

<details>
<summary><b>Command-line tools</b></summary>

```bash
okkhi-enumerate          # devices, modes, controls
okkhi-calib-info [DIR]   # intrinsics, baseline, field of view, minimum range
okkhi-example --left L.yaml --right R.yaml --secs 10 --depth
okkhi-viewer --left L.yaml --right R.yaml
```

</details>

## ROS 2 driver

```bash
ros2 launch okkhi okkhi.launch.py   # arguments: params_file, namespace, baseline
```

<details>
<summary><b>Topics</b></summary>

| topic | type |
|---|---|
| `/okkhi/left/image_raw`, `/okkhi/right/image_raw` | `sensor_msgs/Image` bgr8, 1280x720 |
| `/okkhi/left/camera_info`, `/okkhi/right/camera_info` | `sensor_msgs/CameraInfo` |
| `/okkhi/left/image_rect`, `/okkhi/right/image_rect` | `sensor_msgs/Image`, rectified, computed only while subscribed |
| `/okkhi/depth/image`, `/okkhi/depth/camera_info` | `sensor_msgs/Image` 32FC1, metres |
| `/okkhi/disparity` | `stereo_msgs/DisparityImage` |
| `/okkhi/points` | `sensor_msgs/PointCloud2` x y z rgb |

TF (static, from the launch file): `okkhi_link` → `okkhi_{left,right}_link` →
`okkhi_{left,right}_optical_frame` (z forward, x right, y down).

</details>

<details>
<summary><b>Parameters</b></summary>

All in [`okkhi/config/okkhi.yaml`](okkhi/config/okkhi.yaml): device, resolution, frame rate,
calibration URLs (`package://`, `file://`, `~`), V4L2 controls, and `depth.*` (disparities,
paths, `disparity_offset`, filters). `depth.mask_left_band` (default `false`) is also available
as a driver parameter.

</details>

## Range and accuracy

Baseline 85.5 mm, focal length 949 px (1280x720 per eye), field of view about 68° × 42°.
Minimum range 0.32 m with 256 disparities (0.64 m with 128).

### Measured

One unit, 256 disparities, 4 paths, `disparity_offset` calibrated. The reference is a ChArUco
board pose (PnP) where the board was detected, otherwise a tape measure.

| distance | position in image | reference | depth error |
|---|---|---|---|
| 0.38 m | centre | board | +2.6 mm (+0.68 %) |
| 0.69 m | left | board | +5.8 mm (+0.85 %) |
| 0.74 m | right | board | +3.2 mm (+0.43 %) |
| 0.91 m | centre | board | +3.1 mm (+0.34 %) |
| 1.03 m | centre | board | −2.8 mm (−0.28 %) |
| 1.20 m | centre | tape, textured wall | 0 mm |
| 2.00 m | centre | tape | −33 mm (−1.6 %) |
| 2.85 m | centre | tape | −11 to +10 mm |
| 3.00 m | centre | tape | +18 mm (+0.6 %) |

<sub>Rows from 0.69 m to 1.20 m use the current calibration. The 0.38 m, 0.91 m, 1.03 m and 2–3 m
rows were measured on the same unit with the previous calibration and its own offset. Tape
readings carry about ±30 mm of reference uncertainty. Frame-to-frame noise at 3 m: 3.5 mm
standard deviation.</sub>

### Expected

| distance | expected depth error* |
|---|---|
| 1 m | ± 6 mm |
| 2 m | ± 25 mm |
| 3 m | ± 55 mm |
| 5 m | ± 15 cm |

<sub>*From the stereo geometry with 0.5 px matching noise.</sub>

> [!NOTE]
> At image column *u* the matcher can only search disparities 0 to *u*, so a near object at the
> far left edge reads as farther than it is. Detection withholds a distance there. Set
> `depth.mask_left_band` (or the Explorer checkbox) to blank that band entirely.

Measured on an RTX 4050 Laptop GPU: depth, disparity and point cloud at 30 Hz, about 17 ms per
frame (256 disparities, 4 paths); YOLO11n detection about 2–3 ms per frame (FP16).

## Point cloud

Every valid depth pixel becomes a 3D point, coloured from the left rectified image.

| property | value |
|---|---|
| layout | organised grid: 640 × 360 at the default `cloud_stride` 2 (every second row and column); stride 1 gives 1280 × 720 |
| point | `x y z rgb` as float32, metres; `rgb` packs 0x00RRGGBB in the float's bits (PCL convention) |
| frame | left rectified optical frame: z forward, x right, y down (`okkhi_left_optical_frame`) |
| invalid points | NaN, so the grid keeps its shape (`is_dense = false`) |
| range | 0.32 m to `max_depth` (default 20 m); accuracy as in [Range and accuracy](#range-and-accuracy) |
| cost | computed only when requested: in ROS 2 only while `/okkhi/points` has a subscriber |

Because the cloud is organised, pixel (u, v) of the left image maps directly to point
(u / stride, v / stride), so 2D detections or masks can be lifted to 3D without a search.

- **ROS 2:** `/okkhi/points` (`sensor_msgs/PointCloud2`), viewable in RViz2 as is. Driver
  parameters `depth.cloud_stride` and `depth.max_depth`.
- **Python:** `cam.grab(depth=True, cloud=True).cloud`, a `(360, 640, 4)` float32 array.
- **C++:** `Frame::depth.cloud` (`std::vector<PointXYZRGB>`, `cloud_width` × `cloud_height`).
- **Explorer:** the *Point cloud* view (drag to orbit, Shift-drag to pan, wheel to zoom); the
  depth views also show the 3D point under the cursor.

## 3D object detection

No model is shipped with okkhi. Export any YOLO-style detection ONNX (single output
`(1, 4 + classes, anchors)`, for example Ultralytics YOLOv8 or YOLO11) and place it at
`~/.okkhi/models/yolo11n.onnx`, or pass `--model`. The first run builds a TensorRT engine and
caches it in `~/.cache/okkhi/engines`.

> [!IMPORTANT]
> Model weights carry their own licences (Ultralytics YOLO is AGPL-3.0). Check yours before
> distributing it.

## Calibration

`okkhi/config/calib/` holds the calibration of one specific unit (1280x720 per eye, k1 k2
model). Another unit needs its own files; without them the driver publishes raw images with an
empty CameraInfo, and depth stays off.

## Repository layout

```
okkhi/       ROS 2 driver (stereo_node, launch, config)
okkhi-sdk/   libokkhi, pyokkhi, okkhi-explorer, tools, third_party (libSGM, Dear ImGui)
assets/      logo and diagrams
```

## License

Apache-2.0. Vendored components: libSGM (Apache-2.0) and Dear ImGui (MIT); their licence files
are in `okkhi-sdk/third_party/`.

<div align="center"><sub>Built one disparity at a time.</sub></div>

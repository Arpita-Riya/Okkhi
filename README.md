# okkhi

ROS 2 (Humble) driver for **okkhi**, the GXIVISION-LS1M02 USB stereo camera.

The camera is one UVC device that sends both sensors side by side in one
2560x720 MJPEG frame. The driver is C++ and uses raw V4L2 (ioctl + mmap) and
libjpeg-turbo. It does not link OpenCV.

## Build

```bash
mkdir -p ~/okkhi_ws/src && cd ~/okkhi_ws/src
git clone https://github.com/Arpita-Riya/Okkhi.git okkhi
cd ~/okkhi_ws
rosdep install --from-paths src -y --ignore-src
colcon build
source install/setup.bash
```

## Run

```bash
ros2 launch okkhi okkhi.launch.py   # args: params_file, namespace, baseline
```

Parameters are in `config/okkhi.yaml` (device path, resolution, frame rate,
calibration URLs, V4L2 controls). Calibration URLs accept `package://`,
`file://` and `~`.

## Topics

| topic | type |
|---|---|
| `/okkhi/left/image_raw`, `/okkhi/right/image_raw` | `sensor_msgs/Image` bgr8, 1280x720 |
| `/okkhi/left/camera_info`, `/okkhi/right/camera_info` | `sensor_msgs/CameraInfo` |
| `/okkhi/left/image_rect`, `/okkhi/right/image_rect` | `sensor_msgs/Image` bgr8, rectified; computed only while subscribed |

Left and right images come from the same frame and share one
`header.stamp`. The stamp is the camera's frame start, taken from the UVC
metadata device (`metadata_device`) and mapped to host time.

TF (static, from the launch file): `okkhi_link` to `okkhi_left_link` and
`okkhi_right_link`, then to `okkhi_{left,right}_optical_frame` (z forward,
x right, y down).

## Calibration

`config/calib/` holds the calibration of one specific unit (1280x720 per
eye, radial k1 k2 model, 2026-12-03). Another unit needs its own calibration
files; without them the driver publishes raw images and zero CameraInfo,
and the rectified topics stay off.

## License

Apache-2.0

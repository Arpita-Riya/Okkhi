// pyokkhi: Python bindings for okkhi-sdk. Images come back as numpy arrays
// that own the frame's buffers (no copy). grab() releases the GIL.
//
//   import pyokkhi
//   cam = pyokkhi.Camera()
//   cam.open(left_calibration="left.yaml", right_calibration="right.yaml")
//   f = cam.grab(depth=True)
//   f.left   # (720, 1280, 3) uint8 BGR
//   f.depth  # (720, 1280) float32 metres, NaN invalid

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "okkhi_sdk/camera.hpp"
#include "okkhi_sdk/calibration.hpp"
#include "okkhi_sdk/depth_engine.hpp"
#include "okkhi_sdk/detector.hpp"
#include "okkhi_sdk/self_calib.hpp"

namespace py = pybind11;

namespace
{

// Moves the vector to the heap; the numpy array owns it via a capsule.
template<typename Elem, typename Scalar>
py::object to_numpy(std::vector<Elem> && v, std::vector<py::ssize_t> shape)
{
  if (v.empty()) {
    return py::none();
  }
  auto * heap = new std::vector<Elem>(std::move(v));
  py::capsule owner(heap, [](void * p) {delete static_cast<std::vector<Elem> *>(p);});
  return py::array_t<Scalar>(shape, reinterpret_cast<Scalar *>(heap->data()), owner);
}

py::object image(okkhi::Image && im)
{
  return to_numpy<uint8_t, uint8_t>(
    std::move(im.data), {im.height, im.width, im.channels});
}

struct PyFrame
{
  uint64_t frame_number{0};
  int64_t stamp_mono_ns{0}, stamp_realtime_ns{0};
  std::string stamp_source;
  py::object left, right, left_rect, right_rect, depth, disparity, cloud;
};

void check(okkhi::Status s, const char * what)
{
  if (s != okkhi::Status::kOk) {
    throw std::runtime_error(std::string(what) + ": " + okkhi::toString(s));
  }
}

class PyCamera
{
public:
  void open(
    const std::string & device, const std::string & metadata_device, int width, int height,
    int fps, const std::string & fourcc, const std::string & left_calibration,
    const std::string & right_calibration,
    const std::vector<std::pair<std::string, int>> & controls, int disparity_size, int paths,
    float max_depth, int cloud_stride, double stamp_offset_s, float disparity_offset)
  {
    okkhi::InitParams p;
    p.device = device;
    p.metadata_device = metadata_device;
    p.width = width;
    p.height = height;
    p.fps = fps;
    p.fourcc = fourcc;
    p.left_calibration = left_calibration;
    p.right_calibration = right_calibration;
    p.controls = controls;
    p.depth.disparity_size = disparity_size;
    p.depth.paths = paths;
    p.depth.disparity_offset = disparity_offset;
    p.depth.max_depth = max_depth;
    p.depth.cloud_stride = cloud_stride;
    p.stamp_offset_s = stamp_offset_s;
    okkhi::Status s;
    {
      py::gil_scoped_release nogil;
      s = cam_.open(p);
    }
    check(s, "open");
  }

  // None on timeout or an undecodable frame.
  py::object grab(
    bool rectify, bool depth, bool disparity, bool cloud, int timeout_ms)
  {
    okkhi::GrabParams gp;
    gp.rectify_left = gp.rectify_right = rectify;
    gp.depth = depth;
    gp.disparity = disparity;
    gp.cloud = cloud;
    okkhi::Frame f;
    okkhi::Status s;
    {
      py::gil_scoped_release nogil;
      s = cam_.grab(f, gp, timeout_ms);
    }
    if (s == okkhi::Status::kTimeout || s == okkhi::Status::kBadFrame) {
      return py::none();
    }
    check(s, "grab");
    PyFrame out;
    out.frame_number = f.frame_number;
    out.stamp_mono_ns = f.stamp_mono_ns;
    out.stamp_realtime_ns = f.stamp_realtime_ns;
    out.stamp_source = okkhi::toString(f.stamp_source);
    out.left = image(std::move(f.left));
    out.right = image(std::move(f.right));
    out.left_rect = image(std::move(f.left_rect));
    out.right_rect = image(std::move(f.right_rect));
    out.depth = out.disparity = out.cloud = py::none();
    if (f.has_depth) {
      const auto h = f.depth.height, w = f.depth.width;
      out.depth = to_numpy<float, float>(std::move(f.depth.depth), {h, w});
      out.disparity = to_numpy<float, float>(std::move(f.depth.disparity), {h, w});
      out.cloud = to_numpy<okkhi::PointXYZRGB, float>(
        std::move(f.depth.cloud), {f.depth.cloud_height, f.depth.cloud_width, 4});
    }
    return py::cast(std::move(out));
  }

  void close()
  {
    py::gil_scoped_release nogil;
    cam_.close();
  }

  okkhi::Camera & cam() {return cam_;}

private:
  okkhi::Camera cam_;
};

py::dict calib_dict(const okkhi::CameraCalibration & c)
{
  py::dict d;
  d["name"] = c.name;
  d["width"] = c.width;
  d["height"] = c.height;
  d["distortion_model"] = c.distortion_model;
  d["D"] = c.d;
  d["K"] = c.k;
  d["R"] = c.r;
  d["P"] = c.p;
  return d;
}

okkhi::Image from_numpy(const py::array_t<uint8_t, py::array::c_style | py::array::forcecast> & a)
{
  if (a.ndim() != 3 || a.shape(2) != 3) {
    throw std::invalid_argument("expected (H, W, 3) uint8 BGR");
  }
  okkhi::Image im;
  im.height = static_cast<int>(a.shape(0));
  im.width = static_cast<int>(a.shape(1));
  im.channels = 3;
  im.data.assign(a.data(), a.data() + a.size());
  return im;
}

// Offline depth from saved pairs: same GPU pipeline as Camera.grab(depth=True).
struct PyDepthEngine
{
  std::unique_ptr<okkhi::DepthEngine> e;
  int w{0}, h{0};
  PyDepthEngine(
    const std::string & left_yaml, const std::string & right_yaml, const okkhi::DepthParams & p)
  {
    okkhi::StereoCalibration c;
    c.left = okkhi::loadCalibration(left_yaml);
    c.right = okkhi::loadCalibration(right_yaml);
    e = std::make_unique<okkhi::DepthEngine>(c, p);
    w = static_cast<int>(c.left.width);
    h = static_cast<int>(c.left.height);
  }
  py::dict compute(py::array left, py::array right, bool cloud)
  {
    okkhi::Image l = from_numpy(left), r = from_numpy(right);
    okkhi::DepthOutput o;
    {
      py::gil_scoped_release nogil;
      e->compute(l, r, true, true, cloud, &o);
    }
    py::dict d;
    d["depth"] = to_numpy<float, float>(std::move(o.depth), {h, w});
    d["disparity"] = to_numpy<float, float>(std::move(o.disparity), {h, w});
    d["confidence"] = to_numpy<uint8_t, uint8_t>(std::move(o.confidence), {h, w});
    if (cloud) {
      d["cloud"] = to_numpy<okkhi::PointXYZRGB, float>(
        std::move(o.cloud), {o.cloud_height, o.cloud_width, 4});
    }
    return d;
  }
};

}  // namespace

PYBIND11_MODULE(pyokkhi, m)
{
  m.doc() = "okkhi stereo camera SDK (V4L2 capture, rectification, CUDA depth)";

  py::class_<PyFrame>(m, "Frame")
  .def_readonly("frame_number", &PyFrame::frame_number)
  .def_readonly("stamp_mono_ns", &PyFrame::stamp_mono_ns)
  .def_readonly("stamp_realtime_ns", &PyFrame::stamp_realtime_ns)
  .def_readonly("stamp_source", &PyFrame::stamp_source)
  .def_readonly("left", &PyFrame::left, "raw left eye, (H, W, 3) uint8 BGR")
  .def_readonly("right", &PyFrame::right)
  .def_readonly("left_rect", &PyFrame::left_rect, "None unless grab(rectify=True)")
  .def_readonly("right_rect", &PyFrame::right_rect)
  .def_readonly("depth", &PyFrame::depth, "(H, W) float32 metres, NaN invalid")
  .def_readonly("disparity", &PyFrame::disparity, "(H, W) float32 px, -1 invalid")
  .def_readonly(
    "cloud", &PyFrame::cloud,
    "(H/stride, W/stride, 4) float32 x y z rgb; rgb holds packed 0x00RRGGBB bits");

  py::class_<PyCamera>(m, "Camera")
  .def(py::init<>())
  .def(
    "open", &PyCamera::open,
    py::arg("device") = "/dev/v4l/by-id/usb-VNV_USB_Camera-video-index0",
    py::arg("metadata_device") = "/dev/v4l/by-id/usb-VNV_USB_Camera-video-index1",
    py::arg("width") = 2560, py::arg("height") = 720, py::arg("fps") = 30,
    py::arg("fourcc") = "MJPG", py::arg("left_calibration") = "",
    py::arg("right_calibration") = "",
    py::arg("controls") = std::vector<std::pair<std::string, int>>{},
    py::arg("disparity_size") = 128, py::arg("paths") = 8, py::arg("max_depth") = 20.0f,
    py::arg("cloud_stride") = 2, py::arg("stamp_offset_s") = 0.0,
    py::arg("disparity_offset") = 0.0f)
  .def(
    "grab", &PyCamera::grab, py::arg("rectify") = false, py::arg("depth") = false,
    py::arg("disparity") = false, py::arg("cloud") = false, py::arg("timeout_ms") = 1000,
    "Newest frame, or None on timeout. Releases the GIL while waiting.")
  .def("close", &PyCamera::close)
  .def("is_opened", [](PyCamera & c) {return c.cam().isOpened();})
  .def("__enter__", [](PyCamera & c) -> PyCamera & {return c;})
  .def("__exit__", [](PyCamera & c, py::args) {c.close();})
  .def(
    "calibration", [](PyCamera & c) {
      py::dict d;
      const auto & k = c.cam().calibration();
      d["left"] = calib_dict(k.left);
      d["right"] = calib_dict(k.right);
      d["baseline"] = k.baseline();
      return d;
    })
  .def(
    "depth_intrinsics", [](PyCamera & c) -> py::object {
      if (!c.cam().calibrated()) {
        return py::none();
      }
      const auto g = okkhi::stereoGeometry(c.cam().calibration(), 0.0f);
      py::dict d;
      d["fx"] = g.fx;
      d["fy"] = g.fy;
      d["cx"] = g.cx;
      d["cy"] = g.cy;
      d["baseline"] = g.baseline;
      return d;
    }, "Rectified left intrinsics: the camera model of depth and cloud")
  .def(
    "set_control", [](PyCamera & c, const std::string & n, int v) {
      check(c.cam().setControl(n, v), "set_control");
    })
  .def(
    "get_control", [](PyCamera & c, const std::string & n) {
      int v = 0;
      check(c.cam().getControl(n, &v), "get_control");
      return v;
    })
  .def(
    "stats", [](PyCamera & c) {
      const auto s = c.cam().stats();
      py::dict d;
      d["captured"] = s.captured;
      d["grabbed"] = s.grabbed;
      d["stale_dropped"] = s.stale_dropped;
      d["bad"] = s.bad;
      d["held_warmup"] = s.held_warmup;
      d["metadata_misses"] = s.metadata_misses;
      d["reopens"] = s.reopens;
      d["stamp_source"] = okkhi::toString(s.stamp_source);
      d["device_clock_mhz"] = s.device_clock_mhz;
      return d;
    });

  py::class_<okkhi::DepthParams>(m, "DepthParams")
  .def(py::init<>())
  .def_readwrite("disparity_size", &okkhi::DepthParams::disparity_size)
  .def_readwrite("paths", &okkhi::DepthParams::paths)
  .def_readwrite("p1", &okkhi::DepthParams::p1)
  .def_readwrite("p2", &okkhi::DepthParams::p2)
  .def_readwrite("uniqueness", &okkhi::DepthParams::uniqueness)
  .def_readwrite("max_depth", &okkhi::DepthParams::max_depth)
  .def_readwrite("disparity_offset", &okkhi::DepthParams::disparity_offset)
  .def_readwrite("cloud_stride", &okkhi::DepthParams::cloud_stride)
  .def_readwrite("speckle_filter", &okkhi::DepthParams::speckle_filter)
  .def_readwrite("speckle_radius", &okkhi::DepthParams::speckle_radius)
  .def_readwrite("speckle_min_support", &okkhi::DepthParams::speckle_min_support)
  .def_readwrite("speckle_max_diff", &okkhi::DepthParams::speckle_max_diff)
  .def_readwrite("confidence_threshold", &okkhi::DepthParams::confidence_threshold)
  .def_readwrite("temporal_filter", &okkhi::DepthParams::temporal_filter)
  .def_readwrite("temporal_alpha", &okkhi::DepthParams::temporal_alpha)
  .def_readwrite("temporal_max_diff", &okkhi::DepthParams::temporal_max_diff)
  .def_readwrite("hole_fill_max_gap", &okkhi::DepthParams::hole_fill_max_gap)
  .def_readwrite("mask_left_band", &okkhi::DepthParams::mask_left_band);

  m.def(
    "depth_preset", [](const std::string & name, float offset) {
      static const std::pair<const char *, okkhi::DepthPreset> k[] = {
        {"performance", okkhi::DepthPreset::kPerformance},
        {"quality", okkhi::DepthPreset::kQuality},
        {"navigation", okkhi::DepthPreset::kNavigation},
        {"static", okkhi::DepthPreset::kStatic}};
      for (const auto & kv : k) {
        if (name == kv.first) {
          return okkhi::depthPreset(kv.second, offset);
        }
      }
      throw std::invalid_argument("preset: performance, quality, navigation or static");
    }, py::arg("name"), py::arg("disparity_offset") = 0.0f);

  py::class_<PyDepthEngine>(m, "DepthEngine")
  .def(
    py::init<const std::string &, const std::string &, const okkhi::DepthParams &>(),
    py::arg("left_calibration"), py::arg("right_calibration"),
    py::arg("params") = okkhi::DepthParams{})
  .def(
    "compute", &PyDepthEngine::compute, py::arg("left"), py::arg("right"),
    py::arg("cloud") = false,
    "Raw (unrectified) BGR eyes -> dict(depth, disparity, confidence[, cloud])")
  .def("reset_temporal", [](PyDepthEngine & d) {d.e->resetTemporal();})
  .def(
    "set_row_correction", [](PyDepthEngine & d, float a, float b, float c) {
      d.e->setRowCorrection(a, b, c);
    }, py::arg("a"), py::arg("b") = 0.0f, py::arg("c") = 0.0f);

  py::class_<okkhi::RowCorrection>(m, "RowCorrection")
  .def_readonly("ok", &okkhi::RowCorrection::ok)
  .def_readonly("reason", &okkhi::RowCorrection::reason)
  .def_readonly("a", &okkhi::RowCorrection::a)
  .def_readonly("b", &okkhi::RowCorrection::b)
  .def_readonly("c", &okkhi::RowCorrection::c)
  .def_readonly("points", &okkhi::RowCorrection::points)
  .def_readonly("cells_covered", &okkhi::RowCorrection::cells_covered)
  .def_readonly("rms_before", &okkhi::RowCorrection::rms_before)
  .def_readonly("rms_after", &okkhi::RowCorrection::rms_after)
  .def_readonly("max_abs", &okkhi::RowCorrection::max_abs)
  .def("__repr__", [](const okkhi::RowCorrection & r) {
      return std::string(r.ok ? "RowCorrection(ok: " : "RowCorrection(refused: ") + r.reason + ")";
    });

  py::class_<okkhi::SelfCalibrator>(m, "SelfCalibrator",
    "Measures the rectified row misalignment from scene texture (dy = right - left row).")
  .def(py::init<>())
  .def(
    "add_frame", [](okkhi::SelfCalibrator & s, py::array l, py::array r,
    py::array_t<float, py::array::c_style | py::array::forcecast> disp) {
      okkhi::Image li = from_numpy(l), ri = from_numpy(r);
      std::vector<float> d(disp.data(), disp.data() + disp.size());
      py::gil_scoped_release nogil;
      return s.addFrame(li, ri, d);
    }, py::arg("left_rect"), py::arg("right_rect"), py::arg("disparity"))
  .def("solve", &okkhi::SelfCalibrator::solve)
  .def("reset", &okkhi::SelfCalibrator::reset)
  .def("points", &okkhi::SelfCalibrator::points)
  .def("textured", &okkhi::SelfCalibrator::textured)
  .def("border", &okkhi::SelfCalibrator::border);

  py::class_<okkhi::Detection>(m, "Detection")
  .def_readonly("class_id", &okkhi::Detection::class_id)
  .def_readonly("label", &okkhi::Detection::label)
  .def_readonly("score", &okkhi::Detection::score)
  .def_property_readonly("box", [](const okkhi::Detection & d) {
      return py::make_tuple(d.x1, d.y1, d.x2, d.y2);
    })
  .def_readonly("has_3d", &okkhi::Detection::has_3d)
  .def_property_readonly("xyz", [](const okkhi::Detection & d) {return py::make_tuple(d.x, d.y, d.z);})
  .def_readonly("distance", &okkhi::Detection::distance)
  .def_readonly("width_m", &okkhi::Detection::width_m)
  .def_readonly("height_m", &okkhi::Detection::height_m)
  .def_readonly("track_id", &okkhi::Detection::track_id)
  .def("__repr__", [](const okkhi::Detection & d) {
      char b[160];
      std::snprintf(b, sizeof(b), "Detection(%s %.2f [%.0f %.0f %.0f %.0f]%s)", d.label.c_str(),
        d.score, d.x1, d.y1, d.x2, d.y2, d.has_3d ? (" " + std::to_string(d.z).substr(0, 5) + " m").c_str() : "");
      return std::string(b);
    });

#ifdef OKKHI_PY_DETECT
  py::class_<okkhi::Detector>(m, "Detector",
    "TensorRT YOLO-style detector (any (1, 4+nc, anchors) ONNX). Engine cached in ~/.cache/okkhi.")
  .def(py::init([](const std::string & onnx, float score, float iou, bool fp16,
    const std::string & labels) {
      okkhi::DetectorParams p;
      p.onnx_path = onnx;
      p.score_threshold = score;
      p.nms_iou = iou;
      p.fp16 = fp16;
      p.labels_path = labels;
      return std::make_unique<okkhi::Detector>(p);
    }), py::arg("onnx"), py::arg("score_threshold") = 0.4f, py::arg("nms_iou") = 0.45f,
    py::arg("fp16") = true, py::arg("labels") = "")
  .def("detect", [](okkhi::Detector & d, py::array img) {
      okkhi::Image im = from_numpy(img);
      py::gil_scoped_release nogil;
      return d.detect(im);
    })
  .def_property_readonly("info", &okkhi::Detector::engineInfo)
  .def_property_readonly("labels", &okkhi::Detector::labels)
  .def_property_readonly("last_ms", &okkhi::Detector::lastInferenceMs);
#endif

  m.def("control_names", &okkhi::Camera::controlNames);
  m.def("cuda", &okkhi::DepthEngine::compiledWithCuda, "True if built with GPU depth");
  m.def(
    "list_devices", []() {
      py::list out;
      for (const auto & d : okkhi::Camera::listDevices()) {
        py::dict e;
        e["path"] = d.path;
        e["by_id"] = d.by_id;
        e["card"] = d.card;
        e["bus"] = d.bus;
        e["video"] = d.video_capture;
        e["metadata"] = d.metadata_capture;
        e["okkhi"] = d.okkhi;
        e["modes"] = d.modes;
        out.append(e);
      }
      return out;
    });
}

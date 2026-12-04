// okkhi object detection (libokkhi_detect, optional, needs TensorRT).
//
// Model-agnostic: loads any YOLO-style detection ONNX whose single output is
// (1, 4 + num_classes, anchors) with boxes as (cx, cy, w, h) in input pixels
// and per-class scores (Ultralytics YOLOv8 / YOLO11 export layout). No model
// ships with the SDK: export one yourself and respect its license.
//
// The ONNX is built into a TensorRT engine once (FP16 by default) and cached
// under ~/.cache/okkhi/engines, keyed by TensorRT version, GPU and a hash
// of the ONNX bytes, so a new model, GPU or TensorRT rebuilds it.
//
// detect() runs letterbox + inference on its own CUDA stream; NMS is on the
// CPU. lift3d() turns boxes into 3D objects with the depth image registered
// to the same left rectified image (DepthOutput::depth).
#ifndef OKKHI_SDK__DETECTOR_HPP_
#define OKKHI_SDK__DETECTOR_HPP_

#include <memory>
#include <string>
#include <vector>

#include "okkhi_sdk/depth_math.hpp"
#include "okkhi_sdk/types.hpp"

namespace okkhi
{

struct DetectorParams
{
  std::string onnx_path;
  std::string engine_cache_dir;   // default: $HOME/.cache/okkhi/engines
  bool fp16{true};
  float score_threshold{0.4f};
  float nms_iou{0.45f};
  int max_detections{100};
  // One class name per line. Empty: read the Ultralytics "names" metadata
  // embedded in the ONNX, else "class N".
  std::string labels_path;
};

struct Detection
{
  int class_id{0};
  std::string label;
  float score{0.0f};
  float x1{0}, y1{0}, x2{0}, y2{0};   // pixels in the input image
  // Filled by lift3d(). Left rectified optical frame, metres.
  bool has_3d{false};
  float x{0}, y{0}, z{0};             // centre of the object's visible surface
  float distance{0};                  // |(x, y, z)|
  float width_m{0}, height_m{0};      // box size at depth z
  float depth_valid_fraction{0};      // of the box core with valid depth
  int track_id{-1};                   // set by ObjectTracker
  bool predicted{false};              // ObjectTracker: not seen this frame (coasting)
  bool edge{false};                   // lift3d: box in the left band where stereo cannot match
};

class Detector
{
public:
  // Throws std::runtime_error if TensorRT cannot load or build the model.
  explicit Detector(const DetectorParams & p);
  ~Detector();
  Detector(const Detector &) = delete;
  Detector & operator=(const Detector &) = delete;

  // bgr8 image of any size (letterboxed to the model input).
  std::vector<Detection> detect(const Image & bgr);

  int inputWidth() const;
  int inputHeight() const;
  int numClasses() const;
  const std::vector<std::string> & labels() const;
  std::string engineInfo() const;     // e.g. "yolo11n.onnx FP16, 640x640, 80 classes (cached)"
  double lastInferenceMs() const;     // letterbox + inference, GPU time

  void setScoreThreshold(float t);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Depth (metres, NaN invalid, width x height, registered to the image the
// boxes came from) -> 3D position and size. Uses the median of the valid
// depth in the central 50 % of each box (the centre avoids background at
// the edges). Leaves has_3d false if under 20 % of that core is valid, or
// (edge = true) if the core starts left of min_u: at column u the matcher
// can only search disparities 0..u, so a near object there is matched at
// too small a disparity and reads FARTHER than it is. Pass the depth
// engine's disparity_size as min_u.
void lift3d(
  std::vector<Detection> * dets, const std::vector<float> & depth, int width, int height,
  const StereoGeometry & g, int min_u = 0);

// Constant-velocity 3D tracker: Kalman filter per object (position and
// velocity), greedy association by class and 3D distance, falling back to
// image IoU for objects without depth. Assigns stable track_id values and
// turns raw per-frame detections into a stable list:
//   - a new track needs score >= start_score and min_hits detections
//     before it is reported (one-frame false positives never show),
//   - an existing track keeps matching detections down to keep_score
//     (hysteresis: an object near the threshold does not blink),
//   - a confirmed track missed for up to coast_frames is still reported
//     (predicted = true) at its predicted position,
//   - boxes are smoothed (box_alpha) and 3D comes from the Kalman filter.
// Run the detector at keep_score so the tracker sees the weak detections.
class ObjectTracker
{
public:
  struct Params
  {
    float max_match_distance{0.6f};   // m
    float min_iou{0.3f};              // for detections without 3D
    int max_missed{10};               // frames a track survives unseen
    float process_noise{1.0f};        // m/s^2 (acceleration std)
    float measurement_noise{0.05f};   // m at 1 m, grows with z^2
    float start_score{0.4f};
    float keep_score{0.25f};
    int min_hits{3};
    int coast_frames{5};
    float box_alpha{0.5f};            // weight of the new box (1 = no smoothing)
  };
  ObjectTracker();
  explicit ObjectTracker(const Params & p);
  // stamp_ns: monotonic frame time. Replaces *dets (raw detections of this
  // frame) with the stable output list described above.
  void update(std::vector<Detection> * dets, int64_t stamp_ns);
  void setScores(float start_score, float keep_score);
  void reset();

  struct TrackState {int id; int class_id; float x, y, z, vx, vy, vz; int age, missed, hits;};
  std::vector<TrackState> tracks() const;

private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace okkhi

#endif  // OKKHI_SDK__DETECTOR_HPP_

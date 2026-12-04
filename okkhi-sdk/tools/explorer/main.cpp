// okkhi Explorer: live viewer and control panel for the okkhi stereo camera.
//
//   okkhi-explorer --calib-dir DIR [--disparity-offset PX] [--device PATH]
//
// One window: left / right rectified
// images, colour-mapped depth with the 3D point under the cursor, an orbit
// point cloud, camera controls with their real ranges, depth parameters
// applied live, and capture / depth health.
//
// Threads: capture (Camera::grab, rectify), depth (its own DepthEngine) and
// the UI. The camera opens only once: stop the ROS driver first.

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <csignal>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <ctime>
#include <filesystem>

#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#include "okkhi_sdk/calibration.hpp"
#include "okkhi_sdk/camera.hpp"
#include "okkhi_sdk/depth_engine.hpp"
#include "okkhi_sdk/self_calib.hpp"
#ifdef OKKHI_EXPLORER_DETECT
#include "okkhi_sdk/detector.hpp"
#endif
#include "theme.hpp"
#include "icon/okkhi_icon.hpp"

namespace th = okkhi_theme;
using Clock = std::chrono::steady_clock;

namespace
{

// ---------------------------------------------------------------- options

struct Options
{
  std::string config;               // okkhi.yaml of the ROS driver
  bool offset_given{false};
  std::string device{"/dev/v4l/by-id/usb-VNV_USB_Camera-video-index0"};
  std::string calib_dir;
  float disparity_offset{0.0f};
  std::string fourcc{"MJPG"};
  bool device_default{true};
  bool record{false};               // start MP4 recording at launch (F9 toggles)
  std::string model;                // detection ONNX
  bool detect{false};               // start with detection on
  std::string open_windows;         // --open intrinsics,calibration,log
};

void usage()
{
  std::printf(
    "okkhi-explorer [--config okkhi.yaml] [--calib-dir DIR] [--disparity-offset PX] [--device PATH] [--yuyv] [--record] [--model M.onnx] [--detect] [--open intrinsics,calibration,log]\n"
    "  --model: YOLO-style detection ONNX (default: $OKKHI_MODEL, else ~/.okkhi/models/yolo11n.onnx)\n"
    "  --record: start recording the window to ~/Videos/okkhi/*.mp4 (F9 or Tools menu toggles)\n"
    "  okkhi.yaml (default: $OKKHI_CONFIG, else share/okkhi/config/okkhi.yaml of the sourced\n"
    "  ROS workspace): device,\n"
    "  controls, calibration and depth.disparity_offset as the ROS driver uses them.\n"
    "  Command-line flags override it.\n"
    "  DIR holds left_1280x720.yaml and right_1280x720.yaml (default: $OKKHI_CALIB_DIR)\n"
    "  PX: measured residual disparity bias (okkhi.yaml depth.disparity_offset)\n");
}

// Reads the ROS driver's parameter file (/**: ros__parameters:). Fills only
// what the command line did not set. Returns a message for the log.
std::string load_config(const std::string & path, Options * o, okkhi::InitParams * ip)
{
  YAML::Node root = YAML::LoadFile(path);
  YAML::Node p;
  for (const auto & kv : root) {
    if (kv.second["ros__parameters"]) {
      p = kv.second["ros__parameters"];
      break;
    }
  }
  if (!p) {
    return "no ros__parameters in " + path;
  }
  const std::string dir = path.substr(0, path.find_last_of('/') + 1);
  auto resolve = [&](std::string url) {
      const std::string pkg = "package://okkhi/config/";
      if (url.rfind(pkg, 0) == 0) {
        return dir + url.substr(pkg.size());
      }
      if (url.rfind("file://", 0) == 0) {
        url = url.substr(7);
      }
      if (!url.empty() && url[0] == '~') {
        url = std::string(std::getenv("HOME")) + url.substr(1);
      }
      return url;
    };
  if (p["device"] && o->device_default) {
    o->device = p["device"].as<std::string>();
  }
  if (p["metadata_device"]) {
    ip->metadata_device = p["metadata_device"].as<std::string>();
  }
  if (p["fourcc"] && o->fourcc == "MJPG") {
    o->fourcc = p["fourcc"].as<std::string>();
  }
  if (p["fps"]) {
    ip->fps = p["fps"].as<int>();
  }
  if (o->calib_dir.empty() && p["left_camera_info_url"] && p["right_camera_info_url"]) {
    ip->left_calibration = resolve(p["left_camera_info_url"].as<std::string>());
    ip->right_calibration = resolve(p["right_camera_info_url"].as<std::string>());
  }
  if (!o->offset_given && p["depth.disparity_offset"]) {
    o->disparity_offset = p["depth.disparity_offset"].as<float>();
  }
  int n = 0;
  for (const auto & name : okkhi::Camera::controlNames()) {
    if (p[name]) {
      ip->controls.emplace_back(name, p[name].as<int>());
      ++n;
    }
  }
  return "config " + path + ": " + std::to_string(n) + " controls, disparity offset " +
         std::to_string(o->disparity_offset).substr(0, 4) + " px";
}

// SIGINT / SIGTERM: leave the UI loop cleanly (finishes an MP4 in progress).
std::atomic<bool> g_signal_quit{false};
void on_signal(int) {g_signal_quit = true;}

std::string now_stamp(const char * fmt)
{
  char b[64];
  const std::time_t t = std::time(nullptr);
  std::strftime(b, sizeof(b), fmt, std::localtime(&t));
  return b;
}

// ---------------------------------------------------------------- MP4 recorder

// Records the Explorer window to MP4: glReadPixels each UI frame at most
// 30 times a second, handed to an ffmpeg (libx264) pipe by a writer thread
// so a slow encoder never stalls the UI (frames are dropped instead).
struct Recorder
{
  FILE * pipe{nullptr};
  int w{0}, h{0};
  std::string path;
  std::thread writer;
  std::mutex m;
  std::condition_variable cv;
  std::vector<uint8_t> slot;
  bool has{false}, stop{false};
  Clock::time_point last{};
  uint64_t written{0}, dropped{0};
  Clock::time_point started{};

  bool active() const {return pipe != nullptr;}

  std::string start(int width, int height)
  {
    w = width & ~1;
    h = height & ~1;
    const std::string dir = std::string(std::getenv("HOME")) + "/Videos/okkhi";
    std::filesystem::create_directories(dir);
    path = dir + "/explorer_" + now_stamp("%Y%m%d_%H%M%S") + ".mp4";
    const std::string cmd = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s " +
      std::to_string(w) + "x" + std::to_string(h) + " -r 30 -i - -vf vflip -c:v libx264 "
      "-preset veryfast -crf 20 -pix_fmt yuv420p -movflags +faststart '" + path + "'";
    pipe = popen(cmd.c_str(), "w");
    if (!pipe) {
      return "could not start ffmpeg";
    }
    stop = false;
    has = false;
    written = dropped = 0;
    started = Clock::now();
    writer = std::thread([this] {
        std::vector<uint8_t> buf;
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] {return has || stop;});
            if (!has && stop) {
              break;
            }
            buf.swap(slot);
            has = false;
          }
          if (std::fwrite(buf.data(), 1, buf.size(), pipe) != buf.size()) {
            break;
          }
          ++written;
        }
      });
    return "recording to " + path;
  }

  // Call after rendering, before swapping buffers.
  void capture()
  {
    if (!pipe) {
      return;
    }
    const auto now = Clock::now();
    if (now - last < std::chrono::microseconds(33000)) {
      return;
    }
    last = now;
    std::vector<uint8_t> f(static_cast<size_t>(w) * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, f.data());
    std::lock_guard<std::mutex> lk(m);
    if (has) {
      ++dropped;   // writer still busy with the previous frame
    }
    slot.swap(f);
    has = true;
    cv.notify_one();
  }

  std::string finish()
  {
    if (!pipe) {
      return "";
    }
    {
      std::lock_guard<std::mutex> lk(m);
      stop = true;
    }
    cv.notify_one();
    writer.join();
    pclose(pipe);
    pipe = nullptr;
    return "saved " + path + " (" + std::to_string(written) + " frames, " +
           std::to_string(dropped) + " dropped)";
  }
};

// ---------------------------------------------------------------- calibration job

// Runs src/okkhi/scripts/okkhi_calibrate.sh (driver in calibration mode +
// calibrate_stereo capture + solve) in its own process group, streaming
// its output into the log.
struct CalibJob
{
  pid_t pid{-1};
  std::thread reader;
  std::atomic<bool> running{false};
  std::mutex m;
  std::vector<std::string> lines;
  std::string staging;     // set from OKKHI_CALIB_DONE
  int exit_code{0};
  bool finished{false};

  std::string start(const std::string & script, int count)
  {
    int fd[2];
    if (pipe2(fd, O_CLOEXEC) != 0) {
      return "pipe failed";
    }
    pid = fork();
    if (pid < 0) {
      return "fork failed";
    }
    if (pid == 0) {
      setsid();
      dup2(fd[1], 1);
      dup2(fd[1], 2);
      const std::string c = std::to_string(count);
      execl("/bin/bash", "bash", script.c_str(), c.c_str(), static_cast<char *>(nullptr));
      _exit(127);
    }
    close(fd[1]);
    running = true;
    finished = false;
    staging.clear();
    {
      std::lock_guard<std::mutex> lk(m);
      lines.clear();
    }
    reader = std::thread([this, rfd = fd[0]] {
        FILE * f = fdopen(rfd, "r");
        char buf[1024];
        while (f && std::fgets(buf, sizeof(buf), f)) {
          std::string l(buf);
          while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) {
            l.pop_back();
          }
          std::lock_guard<std::mutex> lk(m);
          if (l.rfind("OKKHI_CALIB_DONE ", 0) == 0) {
            staging = l.substr(17);
          }
          lines.push_back(l);
        }
        if (f) {
          std::fclose(f);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        std::lock_guard<std::mutex> lk(m);
        exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        finished = true;
        running = false;
      });
    return "";
  }
  void cancel()
  {
    if (running && pid > 0) {
      kill(-pid, SIGINT);
    }
  }
  void join()
  {
    if (reader.joinable()) {
      reader.join();
    }
  }
};

// $HOME/.okkhi/<rel>: user data (calibration backups, saved copies, models).
std::string okkhi_home(const std::string & rel)
{
  return std::string(std::getenv("HOME")) + "/.okkhi/" + rel;
}

// Moves the installed calibration YAMLs to a dated backup, then copies the
// staged ones in. Returns a message.
std::string install_calibration(const std::string & staging, const std::string & calib_dir)
{
  namespace fs = std::filesystem;
  const std::string home = std::getenv("HOME");
  (void)home;
  const fs::path backup = okkhi_home("calib_backups/") + now_stamp("%Y-%m-%d_%H%M%S") +
    "_pre_explorer";
  std::error_code ec;
  fs::create_directories(backup, ec);
  for (const char * n : {"left_1280x720.yaml", "right_1280x720.yaml"}) {
    const fs::path src = fs::path(staging) / "calib" / n;
    if (!fs::exists(src)) {
      return std::string("staged ") + n + " missing; nothing changed";
    }
  }
  for (const char * n : {"left_1280x720.yaml", "right_1280x720.yaml"}) {
    const fs::path cur = fs::path(calib_dir) / n;
    if (fs::exists(cur)) {
      fs::copy_file(cur, backup / n, fs::copy_options::overwrite_existing, ec);
      if (ec) {
        return "backup failed: " + ec.message() + "; nothing changed";
      }
    }
  }
  for (const char * n : {"left_1280x720.yaml", "right_1280x720.yaml"}) {
    fs::copy_file(fs::path(staging) / "calib" / n, fs::path(calib_dir) / n,
      fs::copy_options::overwrite_existing, ec);
    if (ec) {
      return "install failed: " + ec.message() + " (old files in " + backup.string() + ")";
    }
  }
  return "installed " + staging + "/calib; previous files in " + backup.string();
}

// Copies a staged calibration (YAMLs + solve log) to dest/. Never touches the
// installed calibration. Returns a message.
std::string save_calibration_copy(const std::string & staging, const std::string & dest)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  // Never overwrite an earlier save.
  if (fs::exists(fs::path(dest) / "left_1280x720.yaml") ||
    fs::exists(fs::path(dest) / "right_1280x720.yaml"))
  {
    return dest + " already holds a calibration; choose another folder";
  }
  fs::create_directories(dest, ec);
  if (ec) {
    return "cannot create " + dest + ": " + ec.message();
  }
  for (const char * n : {"left_1280x720.yaml", "right_1280x720.yaml"}) {
    fs::copy_file(fs::path(staging) / "calib" / n, fs::path(dest) / n,
      fs::copy_options::none, ec);
    if (ec) {
      return std::string("copy ") + n + " failed: " + ec.message();
    }
  }
  fs::copy_file(fs::path(staging) / "calibrate.log", fs::path(dest) / "calibrate.log",
    fs::copy_options::overwrite_existing, ec);
  return "saved a copy to " + dest;
}

// describeCalibration() of DIR/{left,right}_1280x720.yaml, or the error.
std::string describe_dir(const std::string & dir)
{
  try {
    okkhi::StereoCalibration c;
    c.left = okkhi::loadCalibration(dir + "/left_1280x720.yaml");
    c.right = okkhi::loadCalibration(dir + "/right_1280x720.yaml");
    return okkhi::describeCalibration(c);
  } catch (const std::exception & e) {
    return std::string("cannot read calibration: ") + e.what();
  }
}

// ---------------------------------------------------------------- rate meter

struct Rate
{
  std::deque<Clock::time_point> t;
  void tick()
  {
    const auto now = Clock::now();
    t.push_back(now);
    while (!t.empty() && now - t.front() > std::chrono::seconds(2)) {
      t.pop_front();
    }
  }
  double hz() const
  {
    if (t.size() < 2) {
      return 0.0;
    }
    const double s = std::chrono::duration<double>(t.back() - t.front()).count();
    return s > 0 ? (t.size() - 1) / s : 0.0;
  }
};

// ---------------------------------------------------------------- shared state

struct ImageSet
{
  uint64_t frame_number{0};
  int64_t stamp_ns{0};
  okkhi::Image left_rect, right_rect, left_raw, right_raw;
};

struct DepthSet
{
  uint64_t frame_number{0};
  std::shared_ptr<ImageSet> images;   // the frame this depth came from
  okkhi::DepthOutput out;
  double ms{0.0};
};

struct DetSet
{
  uint64_t frame_number{0};
#ifdef OKKHI_EXPLORER_DETECT
  std::vector<okkhi::Detection> dets;
#endif
  bool with_depth{false};
};

struct Shared
{
  // detection
  std::atomic<bool> detect_enabled{false};
  std::atomic<float> detect_score{0.4f};
  std::shared_ptr<DetSet> latest_dets;
  Rate detect_rate;
  double detect_ms{0.0};
  std::string detect_info, detect_error;

  std::mutex m;
  std::condition_variable cv;
  std::atomic<bool> quit{false};

  // capture -> UI / depth
  std::shared_ptr<ImageSet> latest_images;
  bool images_new_for_ui{false};
  bool images_new_for_depth{false};
  Rate capture_rate;

  // depth -> UI
  std::shared_ptr<DepthSet> latest_depth;
  bool depth_new{false};
  Rate depth_rate;
  bool depth_enabled{true};
  bool depth_rebuild{false};
  okkhi::DepthParams depth_params;
  std::string depth_error;
  std::string gpu_name;
  double min_range{0.0};
  okkhi::StereoGeometry geom;
  bool geom_valid{false};

  // self-calibration: row correction applied in the depth engine
  float row_corr[3]{0.0f, 0.0f, 0.0f};
  bool row_corr_dirty{false};
  std::atomic<bool> selfcal_busy{false};
  std::atomic<int> selfcal_progress{0};
  okkhi::RowCorrection selfcal_result;
  bool selfcal_have_result{false};

  // status
  std::string open_error;
  bool opened{false};
};

// ---------------------------------------------------------------- workers

void capture_loop(okkhi::Camera * cam, Shared * sh)
{
  okkhi::GrabParams gp;
  gp.rectify_left = true;
  gp.rectify_right = true;
  while (!sh->quit) {
    auto f = std::make_unique<okkhi::Frame>();
    const okkhi::Status st = cam->grab(*f, gp, 500);
    if (st != okkhi::Status::kOk) {
      continue;
    }
    auto set = std::make_shared<ImageSet>();
    set->frame_number = f->frame_number;
    set->stamp_ns = f->stamp_mono_ns;
    set->left_rect = std::move(f->left_rect);
    set->right_rect = std::move(f->right_rect);
    set->left_raw = std::move(f->left);
    set->right_raw = std::move(f->right);
    {
      std::lock_guard<std::mutex> lk(sh->m);
      sh->latest_images = set;
      sh->images_new_for_ui = true;
      sh->images_new_for_depth = true;
      sh->capture_rate.tick();
    }
    sh->cv.notify_all();
  }
}

void depth_loop(const okkhi::StereoCalibration * calib, Shared * sh)
{
  std::unique_ptr<okkhi::DepthEngine> engine;
  while (!sh->quit) {
    std::shared_ptr<ImageSet> in;
    okkhi::DepthParams want;
    bool rebuild, apply_corr;
    float corr[3];
    {
      std::unique_lock<std::mutex> lk(sh->m);
      sh->cv.wait_for(lk, std::chrono::milliseconds(200), [&] {
        return sh->quit || (sh->images_new_for_depth && sh->depth_enabled) || sh->depth_rebuild;
      });
      if (sh->quit) {
        break;
      }
      rebuild = sh->depth_rebuild || !engine;
      sh->depth_rebuild = false;
      want = sh->depth_params;
      apply_corr = sh->row_corr_dirty || rebuild;
      sh->row_corr_dirty = false;
      std::copy(sh->row_corr, sh->row_corr + 3, corr);
      if (!sh->depth_enabled || !sh->images_new_for_depth) {
        if (!rebuild) {
          continue;
        }
      }
      in = sh->latest_images;
      sh->images_new_for_depth = false;
    }
    if (rebuild) {
      try {
        engine.reset();
        engine = std::make_unique<okkhi::DepthEngine>(*calib, want);
        std::lock_guard<std::mutex> lk(sh->m);
        sh->depth_error.clear();
        sh->gpu_name = engine->deviceName();
        sh->min_range = engine->minRange();
        sh->geom = engine->geometry();
        sh->geom_valid = true;
      } catch (const std::exception & e) {
        std::lock_guard<std::mutex> lk(sh->m);
        sh->depth_error = e.what();
        sh->geom_valid = false;
        engine.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        continue;
      }
    }
    if (apply_corr && engine) {
      engine->setRowCorrection(corr[0], corr[1], corr[2]);
    }
    if (!in || in->left_raw.empty()) {
      continue;
    }
    auto out = std::make_shared<DepthSet>();
    out->frame_number = in->frame_number;
    out->images = in;
    const auto t0 = Clock::now();
    engine->compute(in->left_raw, in->right_raw, true, true, true, &out->out);
    out->ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(sh->m);
    sh->latest_depth = out;
    sh->depth_new = true;
    sh->depth_rate.tick();
  }
}

// Self-calibration: measures the row offset on N fresh frames. The camera's
// rectified images use the calibrated maps (never corrected), so the result
// is absolute, not relative to the correction in use.
void selfcal_loop(Shared * sh, int frames)
{
  okkhi::SelfCalibrator sc;
  uint64_t last = 0;
  int used = 0;
  const auto deadline = Clock::now() + std::chrono::seconds(30);
  while (!sh->quit && used < frames && Clock::now() < deadline) {
    std::shared_ptr<DepthSet> d;
    {
      std::lock_guard<std::mutex> lk(sh->m);
      d = sh->latest_depth;
    }
    if (!d || !d->images || d->frame_number == last || d->images->left_rect.empty() ||
      d->out.disparity.empty())
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      continue;
    }
    last = d->frame_number;
    sc.addFrame(d->images->left_rect, d->images->right_rect, d->out.disparity);
    sh->selfcal_progress = ++used;
    std::this_thread::sleep_for(std::chrono::milliseconds(150));  // spread over time
  }
  okkhi::RowCorrection r = sc.solve();
  if (used < frames && !r.ok) {
    r.reason = "no depth frames (is depth on?): " + r.reason;
  }
  {
    std::lock_guard<std::mutex> lk(sh->m);
    sh->selfcal_result = r;
    sh->selfcal_have_result = true;
  }
  sh->selfcal_busy = false;
}

#ifdef OKKHI_EXPLORER_DETECT
// Detection: newest depth frame (so boxes, depth and image share one
// frame), else the newest image without 3D. Own thread and CUDA stream.
void detect_loop(Shared * sh, std::string model)
{
  std::unique_ptr<okkhi::Detector> det;
  okkhi::ObjectTracker tracker;
  uint64_t last = 0;
  while (!sh->quit) {
    if (!sh->detect_enabled) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }
    if (!det) {
      try {
        {
          std::lock_guard<std::mutex> lk(sh->m);
          sh->detect_info = "loading " + model + " (first run builds a TensorRT engine, ~1 min)";
          sh->detect_error.clear();
        }
        okkhi::DetectorParams p;
        p.onnx_path = model;
        p.score_threshold = sh->detect_score;
        det = std::make_unique<okkhi::Detector>(p);
        std::lock_guard<std::mutex> lk(sh->m);
        sh->detect_info = det->engineInfo();
        std::fprintf(stderr, "[INFO] detection: %s\n", sh->detect_info.c_str());
      } catch (const std::exception & e) {
        std::lock_guard<std::mutex> lk(sh->m);
        sh->detect_error = e.what();
        std::fprintf(stderr, "[ERROR] detection: %s\n", e.what());
        sh->detect_info.clear();
        sh->detect_enabled = false;
        continue;
      }
    }
    std::shared_ptr<DepthSet> d;
    std::shared_ptr<ImageSet> im;
    okkhi::StereoGeometry g{};
    bool g_ok;
    {
      std::lock_guard<std::mutex> lk(sh->m);
      d = sh->latest_depth;
      im = d && d->images ? d->images : sh->latest_images;
      g = sh->geom;
      g_ok = sh->geom_valid;
    }
    if (!im || im->frame_number == last || im->left_rect.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      continue;
    }
    last = im->frame_number;
    // Detector at the keep score; the tracker starts tracks only at the
    // full score (hysteresis) and confirms them over 3 frames.
    const float start = sh->detect_score;
    det->setScoreThreshold(0.6f * start);
    tracker.setScores(start, 0.6f * start);
    auto out = std::make_shared<DetSet>();
    out->frame_number = im->frame_number;
    out->dets = det->detect(im->left_rect);
    if (d && d->images == im && g_ok && !d->out.depth.empty()) {
      int dsz;
      {
        std::lock_guard<std::mutex> lk(sh->m);
        dsz = sh->depth_params.disparity_size;
      }
      okkhi::lift3d(&out->dets, d->out.depth, d->out.width, d->out.height, g, dsz);
      out->with_depth = true;
    }
    tracker.update(&out->dets, im->stamp_ns);
    std::lock_guard<std::mutex> lk(sh->m);
    sh->latest_dets = out;
    sh->detect_rate.tick();
    sh->detect_ms = 0.8 * sh->detect_ms + 0.2 * det->lastInferenceMs();
  }
}
#endif

// ---------------------------------------------------------------- colour maps

// Turbo colormap (Google, Apache-2.0), 256 entries generated from the
// published polynomial approximation.
std::array<std::array<uint8_t, 3>, 256> make_turbo()
{
  std::array<std::array<uint8_t, 3>, 256> lut{};
  for (int i = 0; i < 256; ++i) {
    const double x = i / 255.0;
    const double r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 +
      x * (-152.94239396 + x * 59.28637943))));
    const double g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 +
      x * (4.27729857 + x * 2.82956604))));
    const double b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 +
      x * (-89.90310912 + x * 27.34824973))));
    auto q = [](double v) {return static_cast<uint8_t>(std::clamp(v, 0.0, 1.0) * 255.0 + 0.5);};
    lut[i] = {q(r), q(g), q(b)};
  }
  return lut;
}

// Depth (m) -> RGB. Near = warm, far = cool (turbo reversed); invalid = dark.
void colorize_depth(
  const std::vector<float> & depth, int w, int h, float zmin, float zmax,
  std::vector<uint8_t> * rgb)
{
  static const auto lut = make_turbo();
  rgb->resize(static_cast<size_t>(w) * h * 3);
  const float inv = 1.0f / std::max(zmax - zmin, 1e-3f);
  for (size_t i = 0; i < depth.size(); ++i) {
    const float z = depth[i];
    uint8_t * p = rgb->data() + i * 3;
    if (!std::isfinite(z) || z <= 0.0f) {
      p[0] = 18; p[1] = 14; p[2] = 20;
      continue;
    }
    const float t = std::clamp((z - zmin) * inv, 0.0f, 1.0f);
    const auto & c = lut[255 - static_cast<int>(t * 255.0f)];
    p[0] = c[0]; p[1] = c[1]; p[2] = c[2];
  }
}

// ---------------------------------------------------------------- GL helpers

struct Texture
{
  GLuint id{0};
  int w{0}, h{0};
  void upload(const uint8_t * data, int width, int height, GLenum format)
  {
    if (!id) {
      glGenTextures(1, &id);
    }
    glBindTexture(GL_TEXTURE_2D, id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (width != w || height != h) {
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, width, height, 0, format, GL_UNSIGNED_BYTE, data);
      w = width;
      h = height;
    } else {
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, format, GL_UNSIGNED_BYTE, data);
    }
  }
  ImTextureID im() const {return static_cast<ImTextureID>(id);}
};

GLuint compile(GLenum type, const char * src)
{
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[1024];
    glGetShaderInfoLog(s, sizeof(log), nullptr, log);
    std::fprintf(stderr, "shader: %s\n", log);
  }
  return s;
}

// Column-major 4x4.
using Mat4 = std::array<float, 16>;

Mat4 mul(const Mat4 & a, const Mat4 & b)
{
  Mat4 r{};
  for (int c = 0; c < 4; ++c) {
    for (int rr = 0; rr < 4; ++rr) {
      float s = 0;
      for (int k = 0; k < 4; ++k) {
        s += a[k * 4 + rr] * b[c * 4 + k];
      }
      r[c * 4 + rr] = s;
    }
  }
  return r;
}

Mat4 perspective(float fovy, float aspect, float zn, float zf)
{
  const float f = 1.0f / std::tan(fovy / 2);
  Mat4 m{};
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (zf + zn) / (zn - zf);
  m[11] = -1;
  m[14] = 2 * zf * zn / (zn - zf);
  return m;
}

Mat4 look_at(const float e[3], const float c[3], const float up[3])
{
  float f[3] = {c[0] - e[0], c[1] - e[1], c[2] - e[2]};
  float fl = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
  for (float & v : f) {v /= fl;}
  float s[3] = {f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]};
  float sl = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
  for (float & v : s) {v /= sl;}
  const float u[3] = {s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]};
  Mat4 m{};
  m[0] = s[0]; m[4] = s[1]; m[8] = s[2];
  m[1] = u[0]; m[5] = u[1]; m[9] = u[2];
  m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2];
  m[12] = -(s[0] * e[0] + s[1] * e[1] + s[2] * e[2]);
  m[13] = -(u[0] * e[0] + u[1] * e[1] + u[2] * e[2]);
  m[14] = f[0] * e[0] + f[1] * e[1] + f[2] * e[2];
  m[15] = 1;
  return m;
}

// Point cloud rendered into an offscreen texture shown by ImGui.
struct CloudView
{
  GLuint fbo{0}, color{0}, depth_rb{0}, vao{0}, vbo{0}, prog{0}, grid_vao{0}, grid_vbo{0};
  int w{0}, h{0};
  int n_points{0}, n_grid{0};
  // orbit camera around a target in the camera optical frame
  float yaw{0.0f}, pitch{-0.25f}, dist{2.5f};
  float target[3]{0.0f, 0.0f, 1.5f};
  float point_size{2.0f};
  bool color_by_depth{false};

  void init()
  {
    const char * vs =
      "#version 330 core\n"
      "layout(location=0) in vec3 p; layout(location=1) in vec3 c;\n"
      "uniform mat4 mvp; uniform float psize; out vec3 vc;\n"
      "void main(){ gl_Position = mvp * vec4(p, 1.0); gl_PointSize = psize; vc = c; }\n";
    const char * fs =
      "#version 330 core\n in vec3 vc; out vec4 o; void main(){ o = vec4(vc, 1.0); }\n";
    prog = glCreateProgram();
    glAttachShader(prog, compile(GL_VERTEX_SHADER, vs));
    glAttachShader(prog, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(prog);
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, reinterpret_cast<void *>(0));
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, reinterpret_cast<void *>(12));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    // ground grid (y = +1.0 m below the camera, optical frame y down) + camera axes
    std::vector<float> g;
    auto line = [&](float x0, float y0, float z0, float x1, float y1, float z1, const ImVec4 & c) {
      g.insert(g.end(), {x0, y0, z0, c.x, c.y, c.z, x1, y1, z1, c.x, c.y, c.z});
    };
    const ImVec4 gc{0.25f, 0.12f, 0.20f, 1};
    for (int i = -5; i <= 5; ++i) {
      line(i * 1.0f, 1.0f, 0.0f, i * 1.0f, 1.0f, 10.0f, gc);
    }
    for (int k = 0; k <= 10; ++k) {
      line(-5.0f, 1.0f, k * 1.0f, 5.0f, 1.0f, k * 1.0f, gc);
    }
    line(0, 0, 0, 0.3f, 0, 0, th::kErr);
    line(0, 0, 0, 0, 0.3f, 0, th::kOk);
    line(0, 0, 0, 0, 0, 0.3f, th::kHotPink);
    n_grid = static_cast<int>(g.size() / 6);
    glGenVertexArrays(1, &grid_vao);
    glGenBuffers(1, &grid_vbo);
    glBindVertexArray(grid_vao);
    glBindBuffer(GL_ARRAY_BUFFER, grid_vbo);
    glBufferData(GL_ARRAY_BUFFER, g.size() * sizeof(float), g.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, reinterpret_cast<void *>(0));
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, reinterpret_cast<void *>(12));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
  }

  void resize(int nw, int nh)
  {
    if (nw == w && nh == h && fbo) {
      return;
    }
    w = std::max(nw, 16);
    h = std::max(nh, 16);
    if (!fbo) {
      glGenFramebuffers(1, &fbo);
      glGenTextures(1, &color);
      glGenRenderbuffers(1, &depth_rb);
    }
    glBindTexture(GL_TEXTURE_2D, color);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }

  void upload(const okkhi::DepthOutput & d, float zmin, float zmax)
  {
    static const auto lut = make_turbo();
    std::vector<float> buf;
    buf.reserve(d.cloud.size() * 6);
    const float inv = 1.0f / std::max(zmax - zmin, 1e-3f);
    for (const auto & p : d.cloud) {
      if (!std::isfinite(p.z)) {
        continue;
      }
      float r, g, b;
      if (color_by_depth) {
        const float t = std::clamp((p.z - zmin) * inv, 0.0f, 1.0f);
        const auto & c = lut[255 - static_cast<int>(t * 255.0f)];
        r = c[0] / 255.0f; g = c[1] / 255.0f; b = c[2] / 255.0f;
      } else {
        uint32_t bits;
        std::memcpy(&bits, &p.rgb, 4);
        r = ((bits >> 16) & 0xff) / 255.0f;
        g = ((bits >> 8) & 0xff) / 255.0f;
        b = (bits & 0xff) / 255.0f;
      }
      buf.insert(buf.end(), {p.x, p.y, p.z, r, g, b});
    }
    n_points = static_cast<int>(buf.size() / 6);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, buf.size() * sizeof(float), buf.data(), GL_STREAM_DRAW);
  }

  void render()
  {
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, w, h);
    glClearColor(th::kBg.x, th::kBg.y, th::kBg.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    // Optical frame: x right, y down, z forward. Orbit eye around target.
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float eye[3] = {
      target[0] + dist * cp * std::sin(yaw),
      target[1] + dist * sp,
      target[2] - dist * cp * std::cos(yaw)};
    const float up[3] = {0.0f, -1.0f, 0.0f};
    const Mat4 mvp = mul(perspective(0.9f, static_cast<float>(w) / h, 0.05f, 100.0f),
      look_at(eye, target, up));
    glUseProgram(prog);
    glUniformMatrix4fv(glGetUniformLocation(prog, "mvp"), 1, GL_FALSE, mvp.data());
    glUniform1f(glGetUniformLocation(prog, "psize"), 1.0f);
    glBindVertexArray(grid_vao);
    glDrawArrays(GL_LINES, 0, n_grid);
    glUniform1f(glGetUniformLocation(prog, "psize"), point_size);
    glBindVertexArray(vao);
    glDrawArrays(GL_POINTS, 0, n_points);
    glBindVertexArray(0);
    glDisable(GL_DEPTH_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }
};

// ---------------------------------------------------------------- UI pieces

// Draws an image fitted into the available region; returns the image rect.
bool fit_image(const Texture & t, ImVec2 avail, ImVec2 * p0, ImVec2 * size)
{
  if (!t.id || t.w == 0) {
    ImGui::Dummy(avail);
    return false;
  }
  const float s = std::min(avail.x / t.w, avail.y / t.h);
  const ImVec2 sz(t.w * s, t.h * s);
  const ImVec2 cur = ImGui::GetCursorScreenPos();
  const ImVec2 off((avail.x - sz.x) * 0.5f, (avail.y - sz.y) * 0.5f);
  ImGui::SetCursorScreenPos(ImVec2(cur.x + off.x, cur.y + off.y));
  ImGui::Image(t.im(), sz);
  *p0 = ImVec2(cur.x + off.x, cur.y + off.y);
  *size = sz;
  return true;
}

const char * pretty(const std::string & n)
{
  static const std::pair<const char *, const char *> m[] = {
    {"auto_exposure", "Exposure mode"}, {"exposure_time_absolute", "Exposure (100 us)"},
    {"gain", "Gain"}, {"brightness", "Brightness"}, {"contrast", "Contrast"},
    {"saturation", "Saturation"}, {"hue", "Hue"}, {"gamma", "Gamma"}, {"sharpness", "Sharpness"},
    {"white_balance_automatic", "Auto white balance"},
    {"white_balance_temperature", "White balance (K)"},
    {"power_line_frequency", "Anti-flicker"}, {"backlight_compensation", "Backlight comp."}};
  for (const auto & kv : m) {
    if (n == kv.first) {
      return kv.second;
    }
  }
  return n.c_str();
}

void stat_row(const char * k, const char * fmt, ...) IM_FMTARGS(2);
void stat_row(const char * k, const char * fmt, ...)
{
  ImGui::TextColored(th::kTextDim, "%s", k);
  ImGui::SameLine(150);
  va_list a;
  va_start(a, fmt);
  ImGui::TextV(fmt, a);
  va_end(a);
}

}  // namespace

// <prefix>/<rel> of the first AMENT_PREFIX_PATH entry that has it, with
// symlinks resolved (a --symlink-install workspace lands in src/), or "".
std::string find_in_ament(const std::string & rel)
{
  const char * e = std::getenv("AMENT_PREFIX_PATH");
  if (!e) {
    return "";
  }
  const std::string all = e;
  size_t a = 0;
  while (a <= all.size()) {
    const size_t b = all.find(':', a);
    const std::string pre = all.substr(a, b == std::string::npos ? std::string::npos : b - a);
    std::error_code ec;
    const std::filesystem::path f = std::filesystem::path(pre) / rel;
    if (!pre.empty() && std::filesystem::exists(f, ec)) {
      const auto c = std::filesystem::canonical(f, ec);
      return ec ? f.string() : c.string();
    }
    if (b == std::string::npos) {
      break;
    }
    a = b + 1;
  }
  return "";
}

// ---------------------------------------------------------------- main

int main(int argc, char ** argv)
{
  Options o;
  if (const char * e = std::getenv("OKKHI_CALIB_DIR")) {
    o.calib_dir = e;
  }
  if (const char * e = std::getenv("OKKHI_CONFIG")) {
    o.config = e;
  } else {
    o.config = find_in_ament("share/okkhi/config/okkhi.yaml");   // "" if not installed
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {return i + 1 < argc ? argv[++i] : "";};
    if (a == "--config") {
      o.config = next();
    } else if (a == "--calib-dir") {
      o.calib_dir = next();
    } else if (a == "--disparity-offset") {
      o.disparity_offset = std::stof(next());
      o.offset_given = true;
    } else if (a == "--device") {
      o.device = next();
      o.device_default = false;
    } else if (a == "--model") {
      o.model = next();
    } else if (a == "--open") {
      o.open_windows = next();
    } else if (a == "--detect") {
      o.detect = true;
    } else if (a == "--record") {
      o.record = true;
    } else if (a == "--yuyv") {
      o.fourcc = "YUYV";
    } else {
      usage();
      return a == "-h" || a == "--help" ? 0 : 2;
    }
  }

  // ---- camera
  okkhi::Camera cam;
  okkhi::InitParams ip;
  std::string config_msg;
  if (!o.config.empty()) {
    try {
      config_msg = load_config(o.config, &o, &ip);
    } catch (const std::exception & e) {
      config_msg = "config " + o.config + " not used: " + e.what();
    }
    std::fprintf(stderr, "[INFO] %s\n", config_msg.c_str());
  }
  ip.device = o.device;
  ip.fourcc = o.fourcc;
  if (o.fourcc == "YUYV") {
    ip.fps = 5;
  }
  if (!o.calib_dir.empty()) {
    ip.left_calibration = o.calib_dir + "/left_1280x720.yaml";
    ip.right_calibration = o.calib_dir + "/right_1280x720.yaml";
  }
  ip.depth = okkhi::depthPreset(okkhi::DepthPreset::kQuality, o.disparity_offset);
  Shared sh;
  sh.depth_params = ip.depth;
  std::vector<std::string> log_lines;
  if (!config_msg.empty()) {
    log_lines.push_back("INFO  " + config_msg);
  }
  std::mutex log_m;
  ip.log = [&](okkhi::LogLevel lv, const std::string & msg) {
    static const char * n[] = {"DEBUG", "INFO", "WARN", "ERROR"};
    std::fprintf(stderr, "[%s] %s\n", n[static_cast<int>(lv)], msg.c_str());
    std::lock_guard<std::mutex> lk(log_m);
    log_lines.push_back(std::string(n[static_cast<int>(lv)]) + "  " + msg);
    if (log_lines.size() > 200) {
      log_lines.erase(log_lines.begin());
    }
  };
  const okkhi::Status ost = cam.open(ip);
  sh.opened = ost == okkhi::Status::kOk;
  if (!sh.opened) {
    sh.open_error = std::string("open failed: ") + okkhi::toString(ost) +
      " (is the ROS driver still running?)";
  }
  bool calibrated = sh.opened && cam.calibrated();
  sh.depth_enabled = calibrated;

  // ---- window
  if (!glfwInit()) {
    std::fprintf(stderr, "glfwInit failed\n");
    return 1;
  }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  // X11 WM_CLASS matches okkhi-explorer.desktop (StartupWMClass), so the
  // dock and alt-tab show the okkhi icon.
  glfwWindowHintString(GLFW_X11_CLASS_NAME, "okkhi-explorer");
  glfwWindowHintString(GLFW_X11_INSTANCE_NAME, "okkhi-explorer");
  GLFWwindow * win = glfwCreateWindow(1600, 950, "okkhi Explorer", nullptr, nullptr);
  if (!win) {
    std::fprintf(stderr, "window creation failed\n");
    return 1;
  }
  {
    GLFWimage icons[3];
    for (int i = 0; i < 3; ++i) {
      icons[i].width = icons[i].height = okkhi_icon::kSizes[i].w;
      icons[i].pixels = const_cast<unsigned char *>(okkhi_icon::kSizes[i].px);
    }
    glfwSetWindowIcon(win, 3, icons);
  }
  glfwMakeContextCurrent(win);
  glfwSwapInterval(1);
  glewExperimental = GL_TRUE;
  glewInit();
  glGetError();  // GLEW on core profiles leaves GL_INVALID_ENUM

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO & io = ImGui::GetIO();
  io.IniFilename = nullptr;
  io.Fonts->AddFontFromFileTTF("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16.0f);
  if (io.Fonts->Fonts.empty()) {
    io.Fonts->AddFontDefault();
  }
  th::apply();
  ImGui_ImplGlfw_InitForOpenGL(win, true);
  ImGui_ImplOpenGL3_Init("#version 330");

  // ---- threads
  std::thread cap_t, dep_t, selfcal_t, det_t;
  if (o.model.empty()) {
    if (const char * e = std::getenv("OKKHI_MODEL")) {
      o.model = e;
    } else {
      o.model = okkhi_home("models/yolo11n.onnx");
    }
  }
  sh.detect_enabled = o.detect;
  auto start_workers = [&]() {
      if (sh.opened) {
        cap_t = std::thread(capture_loop, &cam, &sh);
#ifdef OKKHI_EXPLORER_DETECT
        det_t = std::thread(detect_loop, &sh, o.model);
#endif
        if (calibrated) {
          dep_t = std::thread(depth_loop, &cam.calibration(), &sh);
        }
      }
    };
  auto stop_workers = [&]() {
      sh.quit = true;
      sh.cv.notify_all();
      if (cap_t.joinable()) {cap_t.join();}
      if (dep_t.joinable()) {dep_t.join();}
      if (selfcal_t.joinable()) {selfcal_t.join();}
      if (det_t.joinable()) {det_t.join();}
      sh.quit = false;
      std::lock_guard<std::mutex> lk(sh.m);
      sh.latest_images.reset();
      sh.latest_depth.reset();
      sh.geom_valid = false;
    };
  // Release the camera (for the calibration job) and take it back.
  auto release_camera = [&]() {
      stop_workers();
      cam.close();
      sh.opened = false;
      sh.open_error = "camera released for calibration";
    };
  auto reopen_camera = [&]() {
      const okkhi::Status st = cam.open(ip);
      sh.opened = st == okkhi::Status::kOk;
      sh.open_error = sh.opened ? "" : std::string("reopen failed: ") + okkhi::toString(st);
      calibrated = sh.opened && cam.calibrated();
      {
        std::lock_guard<std::mutex> lk(sh.m);
        sh.depth_enabled = calibrated;
        sh.depth_rebuild = true;
      }
      start_workers();
    };
  start_workers();
  Recorder rec;
  CalibJob calib_job;
  bool show_calib = false;
  bool show_intrinsics = false;
  char save_dir[512] = "";
  show_intrinsics = o.open_windows.find("intrinsics") != std::string::npos;
  show_calib = o.open_windows.find("calibration") != std::string::npos;
  int calib_count = 40;
  std::string calib_msg, rec_msg;
  // The calibration tool is optional (OpenCV, Python); "" = not installed.
  const std::string calib_script = std::getenv("OKKHI_CALIBRATE") ?
    std::string(std::getenv("OKKHI_CALIBRATE")) : find_in_ament("lib/okkhi/okkhi_calibrate.sh");
  const std::string calib_dir = ip.left_calibration.empty() ? "" :
    ip.left_calibration.substr(0, ip.left_calibration.find_last_of('/'));
  auto add_log = [&](const std::string & l) {
      std::lock_guard<std::mutex> lk(log_m);
      log_lines.push_back("INFO  " + l);
      std::fprintf(stderr, "[INFO] %s\n", l.c_str());
    };

  // ---- control ranges (queried once)
  std::vector<okkhi::ControlInfo> controls;
  std::vector<int> control_values;
  if (sh.opened) {
    for (const auto & n : okkhi::Camera::controlNames()) {
      okkhi::ControlInfo ci;
      int v = 0;
      if (cam.queryControl(n, &ci) == okkhi::Status::kOk &&
        cam.getControl(n, &v) == okkhi::Status::kOk)
      {
        controls.push_back(ci);
        control_values.push_back(v);
      }
    }
  }

  Texture tex_left, tex_right, tex_depth, tex_conf;
  std::vector<uint8_t> conf_rgb;
  CloudView cloud;
  cloud.init();
  std::shared_ptr<ImageSet> cur_images;
  std::shared_ptr<DepthSet> cur_depth;
  std::vector<uint8_t> depth_rgb;
  float zmin = 0.3f, zmax = 5.0f;
  bool cloud_dirty = false;
  okkhi::DepthParams edit = sh.depth_params;
  int view = 0;  // 0 left+depth, 1 left, 2 right, 3 depth, 4 cloud, 5 left+right
  int force_view = -1;
  bool show_log = o.open_windows.find("log") != std::string::npos;
  double depth_ms = 0.0;

  auto next_frame = Clock::now();
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  while (!glfwWindowShouldClose(win) && !g_signal_quit) {
    // UI at most 60 fps: the camera is 30 Hz, more only burns GPU time.
    next_frame += std::chrono::microseconds(16667);
    std::this_thread::sleep_until(next_frame);
    if (Clock::now() - next_frame > std::chrono::milliseconds(100)) {
      next_frame = Clock::now();
    }
    glfwPollEvents();

    // ---- take new data
    bool new_img = false, new_depth = false;
    double cap_hz, dep_hz;
    std::string depth_err, gpu;
    double min_range;
    okkhi::StereoGeometry geom;
    bool geom_ok;
    {
      std::lock_guard<std::mutex> lk(sh.m);
      if (sh.images_new_for_ui) {
        cur_images = sh.latest_images;
        sh.images_new_for_ui = false;
        new_img = true;
      }
      if (sh.depth_new) {
        cur_depth = sh.latest_depth;
        sh.depth_new = false;
        new_depth = true;
      }
      cap_hz = sh.capture_rate.hz();
      dep_hz = sh.depth_rate.hz();
      depth_err = sh.depth_error;
      gpu = sh.gpu_name;
      min_range = sh.min_range;
      geom = sh.geom;
      geom_ok = sh.geom_valid;
    }
    if (new_img && cur_images) {
      const auto & L = cur_images->left_rect.empty() ? cur_images->left_raw : cur_images->left_rect;
      const auto & R = cur_images->right_rect.empty() ? cur_images->right_raw : cur_images->right_rect;
      tex_left.upload(L.data.data(), L.width, L.height, GL_BGR);
      tex_right.upload(R.data.data(), R.width, R.height, GL_BGR);
    }
    if (new_depth && cur_depth) {
      depth_ms = 0.8 * depth_ms + 0.2 * cur_depth->ms;
      colorize_depth(cur_depth->out.depth, cur_depth->out.width, cur_depth->out.height,
        zmin, zmax, &depth_rgb);
      tex_depth.upload(depth_rgb.data(), cur_depth->out.width, cur_depth->out.height, GL_RGB);
      if (view == 6 && !cur_depth->out.confidence.empty()) {
        static const auto lut = make_turbo();
        const auto & c = cur_depth->out.confidence;
        conf_rgb.resize(c.size() * 3);
        for (size_t i = 0; i < c.size(); ++i) {
          uint8_t * q = conf_rgb.data() + 3 * i;
          if (c[i] == 0) {
            q[0] = 18; q[1] = 14; q[2] = 20;
          } else {
            const auto & col = lut[std::min(255, c[i] * 255 / 100)];
            q[0] = col[0]; q[1] = col[1]; q[2] = col[2];
          }
        }
        tex_conf.upload(conf_rgb.data(), cur_depth->out.width, cur_depth->out.height, GL_RGB);
      }
      cloud_dirty = true;
    }

    bool rec_toggle = ImGui::IsKeyPressed(ImGuiKey_F9, false);
    if (o.record) {
      rec_toggle = true;
      o.record = false;
    }
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiViewport * vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("##root", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
      ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_MenuBar);

    // ---- menu bar
    if (ImGui::BeginMenuBar()) {
      ImGui::TextColored(th::kHotPink, "okkhi");
      ImGui::TextColored(th::kTextDim, "Explorer");
      ImGui::Separator();
      if (ImGui::BeginMenu("View")) {
        const char * names[] = {"Left + Depth", "Left", "Right", "Depth", "Point cloud",
          "Left + Right", "Confidence"};
        for (int i = 0; i < 7; ++i) {
          if (ImGui::MenuItem(names[i], nullptr, view == i)) {
            force_view = i;
          }
        }
        ImGui::Separator();
        ImGui::MenuItem("Log", nullptr, &show_log);
        ImGui::EndMenu();
      }
      if (ImGui::BeginMenu("Tools")) {
        ImGui::MenuItem("Camera calibration...", nullptr, &show_calib);
        ImGui::MenuItem("Camera intrinsics", nullptr, &show_intrinsics);
        if (ImGui::MenuItem(rec.active() ? "Stop recording" : "Record window to MP4", "F9")) {
          rec_toggle = true;
        }
        ImGui::EndMenu();
      }
      if (rec.active()) {
        const double s = std::chrono::duration<double>(Clock::now() - rec.started).count();
        const bool blink = static_cast<int>(s * 2) % 2 == 0;
        ImGui::TextColored(blink ? th::kErr : th::kPinkDim, "  REC %02d:%02d", static_cast<int>(s) / 60,
          static_cast<int>(s) % 60);
      }
      ImGui::EndMenuBar();
    }

    const float side_w = 380.0f;
    const float status_h = ImGui::GetFrameHeightWithSpacing() + 6;

    // ---- side panel
    ImGui::BeginChild("side", ImVec2(side_w, -status_h), ImGuiChildFlags_None);
    if (!sh.opened) {
      ImGui::TextColored(th::kErr, "%s", sh.open_error.c_str());
    }
    if (ImGui::CollapsingHeader("Device", ImGuiTreeNodeFlags_DefaultOpen)) {
      const okkhi::Stats s = sh.opened ? cam.stats() : okkhi::Stats{};
      stat_row("mode", "%s %dx%d @ %d", ip.fourcc.c_str(), ip.width, ip.height, ip.fps);
      stat_row("capture", "%.1f Hz", cap_hz);
      stat_row("stamps", "%s", s.stamp_source == okkhi::StampSource::kDevicePts ? "device PTS (frame start)" :
        okkhi::toString(s.stamp_source));
      if (s.device_clock_mhz > 0) {
        stat_row("device clock", "%.3f MHz", s.device_clock_mhz);
      }
      stat_row("captured", "%llu", static_cast<unsigned long long>(s.captured));
      stat_row("dropped", "%llu", static_cast<unsigned long long>(s.stale_dropped));
      stat_row("bad / reopens", "%llu / %llu", static_cast<unsigned long long>(s.bad),
        static_cast<unsigned long long>(s.reopens));
      stat_row("calibration", "%s", calibrated ? "loaded" : "none");
      if (geom_ok) {
        stat_row("fx / baseline", "%.1f px / %.2f mm", geom.fx, geom.baseline * 1e3);
      }
    }
    if (sh.opened && ImGui::CollapsingHeader("Camera controls", ImGuiTreeNodeFlags_DefaultOpen)) {
      for (size_t i = 0; i < controls.size(); ++i) {
        const auto & c = controls[i];
        int & v = control_values[i];
        ImGui::PushID(static_cast<int>(i));
        bool changed = false;
        ImGui::SetNextItemWidth(170);
        if (c.is_boolean) {
          bool b = v != 0;
          if (ImGui::Checkbox(pretty(c.name), &b)) {
            v = b ? 1 : 0;
            changed = true;
          }
        } else if (c.is_menu) {
          const char * cur = (v - c.minimum) >= 0 && (v - c.minimum) < static_cast<int>(c.menu_items.size()) ?
            c.menu_items[v - c.minimum].c_str() : "?";
          if (ImGui::BeginCombo(pretty(c.name), cur)) {
            for (int k = c.minimum; k <= c.maximum; ++k) {
              const auto & item = c.menu_items[k - c.minimum];
              if (item.empty()) {
                continue;
              }
              if (ImGui::Selectable(item.c_str(), v == k)) {
                v = k;
                changed = true;
              }
            }
            ImGui::EndCombo();
          }
        } else {
          changed = ImGui::SliderInt(pretty(c.name), &v, c.minimum, c.maximum);
        }
        if (changed) {
          cam.setControl(c.name, v);
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
          v = c.default_value;
          cam.setControl(c.name, v);
        }
        ImGui::PopID();
      }
      ImGui::TextColored(th::kTextDim, "right-click a control: default");
    }
    if (calibrated && ImGui::CollapsingHeader("Depth", ImGuiTreeNodeFlags_DefaultOpen)) {
      bool en;
      {
        std::lock_guard<std::mutex> lk(sh.m);
        en = sh.depth_enabled;
      }
      if (ImGui::Checkbox("compute depth", &en)) {
        std::lock_guard<std::mutex> lk(sh.m);
        sh.depth_enabled = en;
      }
      {
        static int preset = 1;
        ImGui::SetNextItemWidth(170);
        if (ImGui::Combo("preset", &preset, "Performance\0" "Quality\0" "Navigation\0" "Static\0")) {
          const float off = edit.disparity_offset;
          edit = okkhi::depthPreset(static_cast<okkhi::DepthPreset>(preset), off);
        }
      }
      const int sizes[] = {64, 128, 256};
      int si = edit.disparity_size == 64 ? 0 : edit.disparity_size == 128 ? 1 : 2;
      ImGui::SetNextItemWidth(170);
      if (ImGui::Combo("disparities", &si, "64\0" "128\0" "256\0")) {
        edit.disparity_size = sizes[si];
      }
      int pi = edit.paths == 8 ? 1 : 0;
      ImGui::SetNextItemWidth(170);
      if (ImGui::Combo("SGM paths", &pi, "4\0" "8\0")) {
        edit.paths = pi ? 8 : 4;
      }
      ImGui::SetNextItemWidth(170);
      ImGui::SliderInt("P1", &edit.p1, 1, 60);
      ImGui::SetNextItemWidth(170);
      ImGui::SliderInt("P2", &edit.p2, edit.p1 + 1, 400);
      ImGui::SetNextItemWidth(170);
      ImGui::SliderFloat("uniqueness", &edit.uniqueness, 0.5f, 1.0f, "%.2f");
      ImGui::SetNextItemWidth(170);
      ImGui::SliderFloat("max depth m", &edit.max_depth, 1.0f, 40.0f, "%.1f");
      ImGui::SetNextItemWidth(170);
      ImGui::InputFloat("disp. offset px", &edit.disparity_offset, 0.01f, 0.1f, "%.2f");
      ImGui::SeparatorText("filters");
      ImGui::Checkbox("speckle filter", &edit.speckle_filter);
      if (edit.speckle_filter) {
        ImGui::SetNextItemWidth(170);
        ImGui::SliderInt("speckle radius", &edit.speckle_radius, 1, 8);
        ImGui::SetNextItemWidth(170);
        ImGui::SliderInt("min support", &edit.speckle_min_support, 1,
          (2 * edit.speckle_radius + 1) * (2 * edit.speckle_radius + 1));
      }
      ImGui::SetNextItemWidth(170);
      ImGui::SliderInt("min confidence", &edit.confidence_threshold, 0, 100);
      ImGui::Checkbox("temporal (static scenes)", &edit.temporal_filter);
      if (edit.temporal_filter) {
        ImGui::SetNextItemWidth(170);
        ImGui::SliderFloat("new-frame weight", &edit.temporal_alpha, 0.05f, 1.0f, "%.2f");
      }
      ImGui::SetNextItemWidth(170);
      ImGui::SliderInt("hole fill px", &edit.hole_fill_max_gap, 0, 32);
      ImGui::Checkbox("mask left band", &edit.mask_left_band);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Invalidate the first %d columns: near objects there read too far\n"
          "(the matcher can only search disparities 0..u at column u).", edit.disparity_size);
      }
      const bool dirty = edit != sh.depth_params;
      if (!dirty) {
        ImGui::BeginDisabled();
      }
      if (ImGui::Button("Apply depth settings")) {
        std::lock_guard<std::mutex> lk(sh.m);
        sh.depth_params = edit;
        sh.depth_rebuild = true;
        sh.cv.notify_all();
      }
      if (!dirty) {
        ImGui::EndDisabled();
      }
      ImGui::SameLine();
      if (ImGui::Button("Reset")) {
        edit = sh.depth_params;
      }
      ImGui::Separator();
      ImGui::SetNextItemWidth(170);
      ImGui::DragFloatRange2("colour range m", &zmin, &zmax, 0.05f, 0.1f, 40.0f, "%.2f", "%.2f");
      if (!depth_err.empty()) {
        ImGui::TextColored(th::kErr, "%s", depth_err.c_str());
      }
      if (!gpu.empty()) {
        stat_row("GPU", "%s", gpu.c_str());
        stat_row("min range", "%.2f m", min_range);
        stat_row("depth", "%.1f Hz, %.1f ms", dep_hz, depth_ms);
      }
    }
    if (calibrated && ImGui::CollapsingHeader("Self-calibration", ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::TextWrapped("Measures the vertical misalignment of the eyes from scene texture. "
        "Point at a detailed, still scene that fills the view.");
      const bool busy = sh.selfcal_busy;
      if (busy) {
        ImGui::BeginDisabled();
      }
      if (ImGui::Button(busy ? "Measuring..." : "Measure")) {
        sh.selfcal_busy = true;
        sh.selfcal_progress = 0;
        if (selfcal_t.joinable()) {
          selfcal_t.join();
        }
        selfcal_t = std::thread(selfcal_loop, &sh, 10);
      }
      if (busy) {
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::ProgressBar(sh.selfcal_progress / 10.0f, ImVec2(-1, 0));
      }
      okkhi::RowCorrection r;
      bool have;
      float cur[3];
      {
        std::lock_guard<std::mutex> lk(sh.m);
        r = sh.selfcal_result;
        have = sh.selfcal_have_result;
        std::copy(sh.row_corr, sh.row_corr + 3, cur);
      }
      if (have) {
        ImGui::TextColored(r.ok ? th::kOk : th::kWarn, "%s", r.ok ? "measured" : "refused");
        ImGui::TextWrapped("%s", r.reason.c_str());
        // Deadband: the estimator reads ~0.05 px off ChArUco corners
        // (measured on saved pairs), so below 0.15 px a correction
        // can make a good calibration worse. Report "aligned" instead.
        const bool aligned = r.ok && r.max_abs < 0.15f;
        if (aligned) {
          ImGui::TextColored(th::kOk, "aligned: no correction needed (max %.2f px)", r.max_abs);
        }
        if (r.ok && !aligned) {
          stat_row("offset", "%+.2f px (max %.2f)", r.a, r.max_abs);
          stat_row("points / regions", "%d / %d of 9", r.points, r.cells_covered);
          if (ImGui::Button("Apply correction")) {
            std::lock_guard<std::mutex> lk(sh.m);
            sh.row_corr[0] = r.a;
            sh.row_corr[1] = r.b;
            sh.row_corr[2] = r.c;
            sh.row_corr_dirty = true;
            sh.cv.notify_all();
          }
          ImGui::SameLine();
        }
      }
      if (cur[0] != 0.0f || cur[1] != 0.0f || cur[2] != 0.0f) {
        if (ImGui::Button("Undo correction")) {
          std::lock_guard<std::mutex> lk(sh.m);
          std::fill(sh.row_corr, sh.row_corr + 3, 0.0f);
          sh.row_corr_dirty = true;
          sh.cv.notify_all();
        }
        ImGui::TextColored(th::kHotPink, "in use: dy = %+.3f %+.3f un %+.3f vn px", cur[0], cur[1],
          cur[2]);
        ImGui::TextColored(th::kTextDim, "this session only; calibration files unchanged");
      }
    }
#ifdef OKKHI_EXPLORER_DETECT
    if (sh.opened && ImGui::CollapsingHeader("Objects", ImGuiTreeNodeFlags_DefaultOpen)) {
      bool en = sh.detect_enabled;
      if (ImGui::Checkbox("detect objects", &en)) {
        sh.detect_enabled = en;
      }
      float sc = sh.detect_score;
      ImGui::SetNextItemWidth(170);
      if (ImGui::SliderFloat("min score", &sc, 0.1f, 0.95f, "%.2f")) {
        sh.detect_score = sc;
      }
      std::string info, err;
      double dhz, dms;
      std::shared_ptr<DetSet> ds;
      {
        std::lock_guard<std::mutex> lk(sh.m);
        info = sh.detect_info;
        err = sh.detect_error;
        dhz = sh.detect_rate.hz();
        dms = sh.detect_ms;
        ds = sh.latest_dets;
      }
      ImGui::TextColored(th::kTextDim, "%s", o.model.c_str());
      if (!info.empty()) {
        ImGui::TextWrapped("%s", info.c_str());
      }
      if (!err.empty()) {
        ImGui::TextColored(th::kErr, "%s", err.c_str());
      }
      if (en && ds) {
        stat_row("detection", "%.1f Hz, %.1f ms GPU", dhz, dms);
        if (ImGui::BeginTable("objs", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
          ImGui::TableSetupColumn("id");
          ImGui::TableSetupColumn("object");
          ImGui::TableSetupColumn("dist m");
          ImGui::TableSetupColumn("w x h m");
          ImGui::TableHeadersRow();
          for (const auto & d : ds->dets) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%d", d.track_id);
            ImGui::TableNextColumn();
            ImGui::Text("%s %.2f", d.label.c_str(), d.score);
            ImGui::TableNextColumn();
            if (d.has_3d) {
              ImGui::TextColored(th::kHotPink, "%.2f", d.distance);
              ImGui::TableNextColumn();
              ImGui::Text("%.2f x %.2f", d.width_m, d.height_m);
            } else {
              ImGui::TextColored(th::kWarn, "-");
              ImGui::TableNextColumn();
            }
          }
          ImGui::EndTable();
        }
      }
      ImGui::TextColored(th::kTextDim, "model not shipped: export your own ONNX");
    }
#endif
    if (calibrated && ImGui::CollapsingHeader("Point cloud")) {
      ImGui::SetNextItemWidth(170);
      ImGui::SliderFloat("point size", &cloud.point_size, 1.0f, 6.0f, "%.1f");
      if (ImGui::Checkbox("colour by depth", &cloud.color_by_depth)) {
        cloud_dirty = true;
      }
      if (ImGui::Button("Reset view")) {
        cloud.yaw = 0.0f;
        cloud.pitch = -0.25f;
        cloud.dist = 2.5f;
        cloud.target[0] = 0.0f;
        cloud.target[1] = 0.0f;
        cloud.target[2] = 1.5f;
      }
      ImGui::TextColored(th::kTextDim, "drag: orbit  shift-drag: pan  wheel: zoom");
    }
    ImGui::EndChild();
    ImGui::SameLine();

    // ---- main view
    ImGui::BeginChild("main", ImVec2(0, -status_h), ImGuiChildFlags_None,
      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    if (ImGui::BeginTabBar("views")) {
      const char * names[] = {"Left + Depth", "Left", "Right", "Depth", "Point cloud",
        "Left + Right", "Confidence"};
      for (int i = 0; i < 7; ++i) {
        if (ImGui::BeginTabItem(names[i], nullptr,
          force_view == i ? ImGuiTabItemFlags_SetSelected : 0))
        {
          view = i;
          ImGui::EndTabItem();
        }
      }
      force_view = -1;
      ImGui::EndTabBar();
    }
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    ImDrawList * dl = ImGui::GetWindowDrawList();

    // Hover readout over any depth-registered image (left rect or depth).
    auto hover = [&](ImVec2 p0, ImVec2 sz, bool on_depth) {
      if (!cur_depth || !geom_ok || !ImGui::IsItemHovered()) {
        return;
      }
      const ImVec2 m = ImGui::GetMousePos();
      const auto & d = cur_depth->out;
      const int u = static_cast<int>((m.x - p0.x) / sz.x * d.width);
      const int v = static_cast<int>((m.y - p0.y) / sz.y * d.height);
      if (u < 0 || v < 0 || u >= d.width || v >= d.height) {
        return;
      }
      // median of a 5x5 window: steadier than one pixel
      std::vector<float> win;
      for (int dv = -2; dv <= 2; ++dv) {
        for (int du = -2; du <= 2; ++du) {
          const int uu = u + du, vv = v + dv;
          if (uu >= 0 && vv >= 0 && uu < d.width && vv < d.height) {
            const float z = d.depth[static_cast<size_t>(vv) * d.width + uu];
            if (std::isfinite(z)) {
              win.push_back(z);
            }
          }
        }
      }
      dl->AddCircle(m, 6.0f, th::u32(th::kHotPink), 0, 2.0f);
      ImGui::BeginTooltip();
      if (win.empty()) {
        ImGui::TextColored(th::kWarn, "no depth at (%d, %d)", u, v);
      } else {
        std::nth_element(win.begin(), win.begin() + win.size() / 2, win.end());
        const float z = win[win.size() / 2];
        const float x = (u - geom.cx) * z / geom.fx;
        const float y = (v - geom.cy) * z / geom.fy;
        ImGui::TextColored(th::kHotPink, "%.3f m", std::sqrt(x * x + y * y + z * z));
        ImGui::Text("Z %.3f   X %+.3f   Y %+.3f", z, x, y);
        ImGui::TextColored(th::kTextDim, "pixel (%d, %d)%s", u, v, on_depth ? "" : "  left rect");
      }
      ImGui::EndTooltip();
    };

    // Detection overlay on the left rectified image.
    auto overlay = [&](ImVec2 q0, ImVec2 qs) {
#ifdef OKKHI_EXPLORER_DETECT
      std::shared_ptr<DetSet> ds;
      {
        std::lock_guard<std::mutex> lk(sh.m);
        ds = sh.latest_dets;
      }
      if (!sh.detect_enabled || !ds || tex_left.w == 0) {
        return;
      }
      const float k = qs.x / tex_left.w;
      for (const auto & d : ds->dets) {
        const ImVec2 a(q0.x + d.x1 * k, q0.y + d.y1 * k), b(q0.x + d.x2 * k, q0.y + d.y2 * k);
        const float alpha = d.predicted ? 0.45f : 1.0f;
        dl->AddRect(a, b, th::u32(th::kHotPink, alpha), 3.0f, 0, 2.0f);
        char lab[96];
        if (d.has_3d) {
          std::snprintf(lab, sizeof(lab), "#%d %s %.2f  %.2f m", d.track_id, d.label.c_str(),
            d.score, d.distance);
        } else {
          std::snprintf(lab, sizeof(lab), "#%d %s %.2f  %s", d.track_id, d.label.c_str(),
            d.score, d.edge ? "edge, no depth" : "no depth");
        }
        const ImVec2 ts = ImGui::CalcTextSize(lab);
        const ImVec2 t0(a.x, std::max(q0.y, a.y - ts.y - 4));
        dl->AddRectFilled(t0, ImVec2(t0.x + ts.x + 8, t0.y + ts.y + 4),
          th::u32(d.has_3d ? th::kHotPink : th::kWarn, alpha), 3.0f);
        dl->AddText(ImVec2(t0.x + 4, t0.y + 2), th::u32(th::kBg), lab);
      }
#else
      (void)q0; (void)qs;
#endif
    };

    auto two = [&](const Texture & a, const Texture & b, bool a_dep, bool b_dep) {
      const ImVec2 half(avail.x * 0.5f - 4, avail.y);
      ImVec2 p0, sz;
      const ImVec2 c0 = ImGui::GetCursorScreenPos();
      if (fit_image(a, half, &p0, &sz)) {
        if (&a == &tex_left) {overlay(p0, sz);}
        if (a_dep) {hover(p0, sz, false);}
      }
      ImGui::SetCursorScreenPos(ImVec2(c0.x + avail.x * 0.5f + 4, c0.y));
      if (fit_image(b, half, &p0, &sz) && b_dep) {hover(p0, sz, true);}
    };

    ImVec2 p0, sz;
    switch (view) {
      case 0: two(tex_left, tex_depth, true, true); break;
      case 1: if (fit_image(tex_left, avail, &p0, &sz)) {overlay(p0, sz); hover(p0, sz, false);} break;
      case 2: fit_image(tex_right, avail, &p0, &sz); break;
      case 3: if (fit_image(tex_depth, avail, &p0, &sz)) {hover(p0, sz, true);} break;
      case 5: two(tex_left, tex_right, false, false); break;
      case 6: if (fit_image(tex_conf, avail, &p0, &sz)) {hover(p0, sz, true);} break;
      case 4: {
          cloud.resize(static_cast<int>(avail.x), static_cast<int>(avail.y));
          if (cloud_dirty && cur_depth) {
            cloud.upload(cur_depth->out, zmin, zmax);
            cloud_dirty = false;
          }
          cloud.render();
          const ImVec2 c0 = ImGui::GetCursorScreenPos();
          ImGui::Image(static_cast<ImTextureID>(cloud.color), avail, ImVec2(0, 1), ImVec2(1, 0));
          if (ImGui::IsItemHovered()) {
            cloud.dist = std::clamp(cloud.dist * std::pow(0.9f, io.MouseWheel), 0.2f, 50.0f);
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
              const ImVec2 dlt = io.MouseDelta;
              if (io.KeyShift) {
                const float k = cloud.dist * 0.0015f;
                cloud.target[0] -= dlt.x * k * std::cos(cloud.yaw);
                cloud.target[2] -= dlt.x * k * std::sin(cloud.yaw);
                cloud.target[1] -= dlt.y * k;
              } else {
                cloud.yaw += dlt.x * 0.005f;
                cloud.pitch = std::clamp(cloud.pitch + dlt.y * 0.005f, -1.5f, 1.5f);
              }
            }
          }
          dl->AddText(ImVec2(c0.x + 10, c0.y + 8), th::u32(th::kTextDim),
            (std::to_string(cloud.n_points) + " points").c_str());
          break;
        }
      default: break;
    }
    ImGui::EndChild();

    // ---- status bar
    ImGui::Separator();
    ImGui::TextColored(sh.opened ? th::kOk : th::kErr, sh.opened ? "LIVE" : "NO CAMERA");
    ImGui::SameLine();
    ImGui::TextColored(th::kTextDim, "|  capture %.1f Hz  |  depth %.1f Hz %.1f ms  |  UI %.0f fps",
      cap_hz, dep_hz, depth_ms, io.Framerate);
#ifdef OKKHI_EXPLORER_DETECT
    if (sh.detect_enabled) {
      double h, ms;
      size_t n = 0;
      {
        std::lock_guard<std::mutex> lk(sh.m);
        h = sh.detect_rate.hz();
        ms = sh.detect_ms;
        n = sh.latest_dets ? sh.latest_dets->dets.size() : 0;
      }
      ImGui::SameLine();
      ImGui::TextColored(th::kHotPink, "|  objects %zu, %.1f Hz %.1f ms", n, h, ms);
    }
#endif
    if (cur_images) {
      ImGui::SameLine();
      ImGui::TextColored(th::kTextDim, "|  frame %llu",
        static_cast<unsigned long long>(cur_images->frame_number));
    }
    ImGui::End();

    if (show_log) {
      ImGui::SetNextWindowSize(ImVec2(700, 300), ImGuiCond_FirstUseEver);
      ImGui::Begin("Log", &show_log);
      std::lock_guard<std::mutex> lk(log_m);
      for (const auto & l : log_lines) {
        ImGui::TextUnformatted(l.c_str());
      }
      ImGui::SetScrollHereY(1.0f);
      ImGui::End();
    }

    // ---- calibration window
    {
      std::vector<std::string> fresh;
      {
        std::lock_guard<std::mutex> lk(calib_job.m);
        static size_t seen = 0;
        if (calib_job.lines.size() < seen) {
          seen = 0;
        }
        for (; seen < calib_job.lines.size(); ++seen) {
          fresh.push_back(calib_job.lines[seen]);
        }
      }
      for (const auto & l : fresh) {
        add_log(l);
      }
      bool fin;
      {
        std::lock_guard<std::mutex> lk(calib_job.m);
        fin = calib_job.finished;
      }
      if (fin && !calib_job.running && !sh.opened && calib_job.reader.joinable()) {
        calib_job.join();
        int code;
        std::string stg;
        {
          std::lock_guard<std::mutex> lk(calib_job.m);
          code = calib_job.exit_code;
          stg = calib_job.staging;
        }
        calib_msg = stg.empty() ? "calibration did not finish (exit " + std::to_string(code) +
          "), see the log" : "calibration ready in " + stg;
        add_log(calib_msg);
        reopen_camera();
      }
    }
    if (show_intrinsics) {
      ImGui::SetNextWindowSize(ImVec2(640, 440), ImGuiCond_FirstUseEver);
      ImGui::Begin("Camera intrinsics", &show_intrinsics);
      std::string txt;
      if (sh.opened && calibrated) {
        txt = okkhi::describeCalibration(cam.calibration());
      } else if (!calib_dir.empty()) {
        txt = describe_dir(calib_dir);
      } else {
        txt = "no calibration loaded";
      }
      ImGui::TextColored(th::kTextDim, "%s", calib_dir.c_str());
      if (ImGui::Button("Copy")) {
        ImGui::SetClipboardText(("calibration: " + calib_dir + "\n" + txt).c_str());
      }
      ImGui::Separator();
      ImGui::TextUnformatted(txt.c_str());
      ImGui::End();
    }
    if (show_calib) {
      ImGui::SetNextWindowSize(ImVec2(620, 420), ImGuiCond_FirstUseEver);
      ImGui::Begin("Camera calibration", &show_calib);
      ImGui::TextWrapped("Runs the ChArUco stereo calibration (calibrate_stereo): Explorer "
        "releases the camera, the driver starts in calibration mode (YUYV 5 fps) and a capture "
        "window opens. Hold the A4 7x5 board still in many poses, filling every grid cell green "
        "in both eyes. Then the k1 k2 model is solved with a 20 %% hold-out.");
      ImGui::Spacing();
      if (calib_script.empty()) {
        ImGui::TextColored(th::kWarn, "calibration tool not installed (okkhi_calibrate.sh not "
          "found in the sourced workspace; set OKKHI_CALIBRATE to its path)");
        ImGui::BeginDisabled();
      }
      const bool run = calib_job.running;
      if (run) {
        ImGui::BeginDisabled();
      }
      ImGui::SetNextItemWidth(120);
      ImGui::SliderInt("poses", &calib_count, 20, 80);
      ImGui::SameLine();
      if (ImGui::Button("Start calibration")) {
        if (rec.active()) {
          rec_msg = rec.finish();
          add_log(rec_msg);
        }
        release_camera();
        const std::string e = calib_job.start(calib_script, calib_count);
        if (!e.empty()) {
          calib_msg = e;
          reopen_camera();
        } else {
          calib_msg = "running...";
        }
      }
      if (run) {
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
          calib_job.cancel();
        }
      }
      if (calib_script.empty()) {
        ImGui::EndDisabled();
      }
      if (!calib_msg.empty()) {
        ImGui::TextColored(th::kHotPink, "%s", calib_msg.c_str());
      }
      ImGui::BeginChild("calib_log", ImVec2(0, -ImGui::GetFrameHeightWithSpacing() * 3),
        ImGuiChildFlags_Borders);
      {
        std::lock_guard<std::mutex> lk(calib_job.m);
        const size_t n = calib_job.lines.size();
        for (size_t i = n > 300 ? n - 300 : 0; i < n; ++i) {
          const auto & l = calib_job.lines[i];
          const bool key = l.find("HOLD-OUT") != std::string::npos ||
            l.find("RMS") != std::string::npos || l.find("baseline") != std::string::npos;
          ImGui::TextColored(key ? th::kHotPink : th::kText, "%s", l.c_str());
        }
        if (run) {
          ImGui::SetScrollHereY(1.0f);
        }
      }
      ImGui::EndChild();
      std::string stg;
      {
        std::lock_guard<std::mutex> lk(calib_job.m);
        stg = calib_job.staging;
      }
      if (!run && !stg.empty() && !calib_dir.empty()) {
        if (ImGui::CollapsingHeader("New calibration intrinsics", ImGuiTreeNodeFlags_DefaultOpen)) {
          static std::string shown_for, new_txt;
          if (shown_for != stg) {
            new_txt = describe_dir(stg + "/calib");
            shown_for = stg;
          }
          ImGui::TextUnformatted(new_txt.c_str());
        }
        ImGui::TextColored(th::kWarn, "check the hold-out |dy| first; after saving as current, "
          "re-measure depth.disparity_offset");
        if (ImGui::Button("Save as current calibration (backs up the old one)")) {
          release_camera();
          calib_msg = install_calibration(stg, calib_dir);
          add_log(calib_msg);
          {
            // A self-calibration row correction was measured on the old
            // calibration; it does not apply to the new one.
            std::lock_guard<std::mutex> lk(sh.m);
            std::fill(sh.row_corr, sh.row_corr + 3, 0.0f);
            sh.row_corr_dirty = true;
          }
          reopen_camera();
          std::lock_guard<std::mutex> lk(calib_job.m);
          calib_job.staging.clear();
        }
        static std::string save_dir_for;
        if (save_dir_for != stg) {   // new run: new default folder
          save_dir_for = stg;
          const std::string d = okkhi_home("calib_saved/") +
            std::filesystem::path(stg).filename().string();
          std::snprintf(save_dir, sizeof(save_dir), "%s", d.c_str());
        }
        ImGui::SetNextItemWidth(-140);
        ImGui::InputText("##savedir", save_dir, sizeof(save_dir));
        ImGui::SameLine();
        if (ImGui::Button("Save copy")) {
          calib_msg = save_calibration_copy(stg, save_dir);
          add_log(calib_msg);
        }
      }
      ImGui::End();
    }

    if (rec_toggle) {
      if (rec.active()) {
        rec_msg = rec.finish();
      } else {
        int fw0, fh0;
        glfwGetFramebufferSize(win, &fw0, &fh0);
        rec_msg = rec.start(fw0, fh0);
      }
      add_log(rec_msg);
    }

    ImGui::Render();
    int fw, fh;
    glfwGetFramebufferSize(win, &fw, &fh);
    glViewport(0, 0, fw, fh);
    glClearColor(th::kBg.x, th::kBg.y, th::kBg.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    if (rec.active()) {
      if (fw != rec.w && fw != rec.w + 1) {
        rec_msg = rec.finish() + " (window resized)";
        add_log(rec_msg);
      } else {
        rec.capture();
      }
    }
    glfwSwapBuffers(win);
  }

  if (rec.active()) {
    add_log(rec.finish());
  }
  calib_job.cancel();
  calib_job.join();
  sh.quit = true;
  sh.cv.notify_all();
  if (cap_t.joinable()) {cap_t.join();}
  if (dep_t.joinable()) {dep_t.join();}
  if (selfcal_t.joinable()) {selfcal_t.join();}
  if (det_t.joinable()) {det_t.join();}
  cam.close();
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(win);
  glfwTerminate();
  return 0;
}

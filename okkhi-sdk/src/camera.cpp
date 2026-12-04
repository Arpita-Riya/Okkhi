// okkhi-sdk Camera: raw V4L2 capture, UVC device-clock stamps, MJPEG/YUYV
// decode, rectification and optional GPU depth. Ported from the okkhi ROS
// node; no ROS and no OpenCV.

#include "okkhi_sdk/camera.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>  // jpeglib.h needs FILE declared first
#include <jpeglib.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csetjmp>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "device_clock.hpp"
#include "okkhi_sdk/mailbox.hpp"
#include "okkhi_sdk/pinhole_model.hpp"

namespace okkhi
{

namespace
{

// Stereo modes the unit advertises: {full width, height} -> max fps per
// fourcc. Checked with v4l2-ctl on the connected unit and the datasheet.
const std::map<std::pair<int, int>, std::map<std::string, int>> kStereoModes = {
  {{2560, 720}, {{"MJPG", 30}, {"YUYV", 5}}},
  {{1280, 480}, {{"MJPG", 30}, {"YUYV", 15}}},
  {{1280, 360}, {{"MJPG", 30}, {"YUYV", 25}}},
};

const std::vector<std::pair<std::string, uint32_t>> kControls = {
  {"auto_exposure", V4L2_CID_EXPOSURE_AUTO},
  {"exposure_time_absolute", V4L2_CID_EXPOSURE_ABSOLUTE},
  {"gain", V4L2_CID_GAIN},
  {"brightness", V4L2_CID_BRIGHTNESS},
  {"contrast", V4L2_CID_CONTRAST},
  {"saturation", V4L2_CID_SATURATION},
  {"hue", V4L2_CID_HUE},
  {"gamma", V4L2_CID_GAMMA},
  {"sharpness", V4L2_CID_SHARPNESS},
  {"white_balance_automatic", V4L2_CID_AUTO_WHITE_BALANCE},
  {"white_balance_temperature", V4L2_CID_WHITE_BALANCE_TEMPERATURE},
  {"power_line_frequency", V4L2_CID_POWER_LINE_FREQUENCY},
  {"backlight_compensation", V4L2_CID_BACKLIGHT_COMPENSATION},
};

bool control_id(const std::string & name, uint32_t * id)
{
  for (const auto & c : kControls) {
    if (c.first == name) {
      *id = c.second;
      return true;
    }
  }
  return false;
}

int xioctl(int fd, unsigned long req, void * arg)  // NOLINT(runtime/int)
{
  int r;
  do {
    r = ioctl(fd, req, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

std::string fourcc_str(uint32_t f)
{
  return std::string{static_cast<char>(f & 0xFF), static_cast<char>((f >> 8) & 0xFF),
    static_cast<char>((f >> 16) & 0xFF), static_cast<char>((f >> 24) & 0xFF)};
}

int64_t clock_ns(clockid_t id)
{
  timespec ts{};
  clock_gettime(id, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

inline uint8_t clamp8(int v) {return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));}

struct JpegError
{
  jpeg_error_mgr pub;
  jmp_buf jump;
  char msg[JMSG_LENGTH_MAX];
};

void jpeg_error_exit(j_common_ptr cinfo)
{
  auto * err = reinterpret_cast<JpegError *>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, err->msg);
  longjmp(err->jump, 1);
}

void jpeg_silent(j_common_ptr, int) {}

void default_log(LogLevel lvl, const std::string & msg)
{
  static const char * names[] = {"DEBUG", "INFO", "WARN", "ERROR"};
  std::cerr << "[okkhi-sdk " << names[static_cast<int>(lvl)] << "] " << msg << std::endl;
}

void alloc(Image & im, int w, int h)
{
  im.width = w;
  im.height = h;
  im.channels = 3;
  im.data.resize(static_cast<size_t>(w) * h * 3);
}

}  // namespace

// ------------------------------------------------------------------ Impl
struct Camera::Impl
{
  struct Buffer
  {
    void * start{nullptr};
    size_t length{0};
  };
  struct MetaRec
  {
    uint64_t ns;
    uint16_t sof;
    uint32_t pts, stc;
    uint16_t scr_sof;
  };
  // One undecoded frame from the capture thread.
  struct Packet
  {
    std::vector<uint8_t> data;
    size_t bytes{0};
    int64_t mono_ns{0}, realtime_ns{0};
    StampSource src{StampSource::kNone};
    uint64_t number{0};
  };

  InitParams p;
  LogFn log;
  StereoCalibration calib;
  bool calibrated{false};
  std::unique_ptr<PinholeModel> model_l, model_r;
  int eye_w{0};

  // device
  mutable std::mutex dev_m;   // guards fd against setControl/getControl during reopen
  int fd{-1};
  bool streaming{false};
  int bytesperline{0};
  std::vector<Buffer> buffers;
  std::vector<std::pair<std::string, int>> controls;  // applied at every open

  // metadata + device clock (capture thread only)
  int mfd{-1};
  bool meta_streaming{false};
  std::vector<Buffer> meta_bufs;
  std::deque<MetaRec> meta;
  DeviceClock clock;
  int warmup_frames{0};
  bool fit_seen{false};
  std::deque<int64_t> delay_ns;
  static constexpr int kWarmupFrames = 90;

  // pipeline
  Mailbox<Packet> mailbox;
  std::thread capture;
  std::atomic<bool> running{false};
  std::atomic<uint64_t> n_captured{0}, n_grabbed{0}, n_bad{0}, n_held{0}, n_meta_miss{0};
  std::atomic<uint64_t> n_reopen{0};
  std::atomic<int> stamp_src{static_cast<int>(StampSource::kNone)};
  std::atomic<double> clock_mhz{0.0};
  uint64_t number{0};

  // grab thread
  Packet pkt;
  jpeg_decompress_struct jpeg{};
  JpegError jerr{};
  bool jpeg_ready{false};
  std::vector<uint8_t> row;
  std::unique_ptr<DepthEngine> depth;
  bool depth_failed{false};
  std::chrono::steady_clock::time_point last_bad_log{};

  void info(const std::string & m) const {log(LogLevel::kInfo, m);}
  void warn(const std::string & m) const {log(LogLevel::kWarn, m);}
  void error(const std::string & m) const {log(LogLevel::kError, m);}

  // ----------------------------------------------------------- V4L2 io
  void open_device()
  {
    std::lock_guard<std::mutex> lk(dev_m);
    fd = ::open(p.device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("cannot open " + p.device + ": " + strerror(errno));
    }
    v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) {
      throw std::runtime_error("VIDIOC_QUERYCAP failed");
    }
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps :
      cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
      throw std::runtime_error(p.device + " is not a streaming capture node");
    }
    const uint32_t pixfmt = p.fourcc == "MJPG" ? V4L2_PIX_FMT_MJPEG : V4L2_PIX_FMT_YUYV;
    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    f.fmt.pix.width = p.width;
    f.fmt.pix.height = p.height;
    f.fmt.pix.pixelformat = pixfmt;
    f.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &f) < 0) {
      throw std::runtime_error(std::string("VIDIOC_S_FMT failed: ") + strerror(errno));
    }
    if (static_cast<int>(f.fmt.pix.width) != p.width ||
      static_cast<int>(f.fmt.pix.height) != p.height || f.fmt.pix.pixelformat != pixfmt)
    {
      throw std::runtime_error(
              "device negotiated " + fourcc_str(f.fmt.pix.pixelformat) + " " +
              std::to_string(f.fmt.pix.width) + "x" + std::to_string(f.fmt.pix.height) +
              ", asked " + p.fourcc);
    }
    bytesperline = f.fmt.pix.bytesperline;

    v4l2_streamparm sp{};
    sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    sp.parm.capture.timeperframe.numerator = 1;
    sp.parm.capture.timeperframe.denominator = p.fps;
    if (xioctl(fd, VIDIOC_S_PARM, &sp) < 0) {
      throw std::runtime_error("VIDIOC_S_PARM failed");
    }
    const auto & tpf = sp.parm.capture.timeperframe;
    if (tpf.numerator == 0 || tpf.denominator / tpf.numerator != static_cast<uint32_t>(p.fps)) {
      throw std::runtime_error(
              "device negotiated " + std::to_string(tpf.denominator) + "/" +
              std::to_string(tpf.numerator) + " fps, asked " + std::to_string(p.fps));
    }

    apply_controls();
    // uvcvideo refuses a metadata format change (EBUSY) once video buffers
    // exist, so set up metadata first; it is streamed before video STREAMON.
    open_meta();

    v4l2_requestbuffers req{};
    req.count = p.num_buffers;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
      throw std::runtime_error("VIDIOC_REQBUFS failed");
    }
    buffers.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (xioctl(fd, VIDIOC_QUERYBUF, &b) < 0) {
        throw std::runtime_error("VIDIOC_QUERYBUF failed");
      }
      buffers[i].length = b.length;
      buffers[i].start = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
          b.m.offset);
      if (buffers[i].start == MAP_FAILED) {
        buffers[i].start = nullptr;
        throw std::runtime_error("mmap failed");
      }
      if (xioctl(fd, VIDIOC_QBUF, &b) < 0) {
        throw std::runtime_error("VIDIOC_QBUF failed");
      }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
      throw std::runtime_error("VIDIOC_STREAMON failed");
    }
    streaming = true;
    log_controls();
    info(
      "Opened " + p.device + " " + p.fourcc + " " + std::to_string(p.width) + "x" +
      std::to_string(p.height) + "@" + std::to_string(p.fps) + " (" +
      std::to_string(req.count) + " mmap buffers, raw V4L2)");
  }

  // Optional: a failure here only disables device-clock stamps.
  void open_meta()
  {
    clock.reset();
    warmup_frames = 0;
    fit_seen = false;
    delay_ns.clear();
    meta.clear();
    if (p.metadata_device.empty()) {
      return;
    }
    mfd = ::open(p.metadata_device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_META_CAPTURE;
    f.fmt.meta.dataformat = V4L2_META_FMT_UVC;
    v4l2_requestbuffers req{};
    req.count = 8;
    req.type = V4L2_BUF_TYPE_META_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (mfd < 0 || xioctl(mfd, VIDIOC_S_FMT, &f) < 0 ||
      f.fmt.meta.dataformat != V4L2_META_FMT_UVC || xioctl(mfd, VIDIOC_REQBUFS, &req) < 0)
    {
      warn(
        "UVC metadata " + p.metadata_device + " unavailable (" + strerror(errno) +
        "): stamps use USB arrival time");
      close_meta();
      return;
    }
    meta_bufs.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_META_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (xioctl(mfd, VIDIOC_QUERYBUF, &b) < 0) {
        close_meta();
        return;
      }
      meta_bufs[i].length = b.length;
      void * m = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, b.m.offset);
      if (m == MAP_FAILED || xioctl(mfd, VIDIOC_QBUF, &b) < 0) {
        if (m != MAP_FAILED) {
          munmap(m, b.length);
        }
        close_meta();
        return;
      }
      meta_bufs[i].start = m;
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_META_CAPTURE;
    if (xioctl(mfd, VIDIOC_STREAMON, &type) < 0) {
      close_meta();
      return;
    }
    meta_streaming = true;
  }

  void close_meta()
  {
    if (mfd < 0) {
      return;
    }
    if (meta_streaming) {
      v4l2_buf_type type = V4L2_BUF_TYPE_META_CAPTURE;
      xioctl(mfd, VIDIOC_STREAMOFF, &type);
      meta_streaming = false;
    }
    for (auto & b : meta_bufs) {
      if (b.start) {
        munmap(b.start, b.length);
      }
    }
    meta_bufs.clear();
    v4l2_requestbuffers req{};
    req.type = V4L2_BUF_TYPE_META_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    xioctl(mfd, VIDIOC_REQBUFS, &req);
    ::close(mfd);
    mfd = -1;
  }

  // Dequeue all ready metadata buffers. Each holds the UVC payload headers
  // of one frame; the first header carries the PTS and an SCR sample.
  // Layout per header: u64 ns, u16 sof, u8 length, u8 flags, then the
  // header bytes after length/flags (PTS 4 B if flags & 0x04, SCR 6 B if
  // flags & 0x08).
  void drain_meta()
  {
    while (mfd >= 0) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_META_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      if (xioctl(mfd, VIDIOC_DQBUF, &b) < 0) {
        return;  // EAGAIN: nothing ready
      }
      const auto * d = static_cast<const uint8_t *>(meta_bufs[b.index].start);
      if (b.bytesused >= 22 && (d[11] & 0x0c) == 0x0c) {
        MetaRec r{};
        std::memcpy(&r.ns, d, 8);
        std::memcpy(&r.sof, d + 8, 2);
        std::memcpy(&r.pts, d + 12, 4);
        std::memcpy(&r.stc, d + 16, 4);
        std::memcpy(&r.scr_sof, d + 20, 2);
        meta.push_back(r);
        while (meta.size() > 16) {
          meta.pop_front();
        }
      }
      xioctl(mfd, VIDIOC_QBUF, &b);
    }
  }

  // Device-clock stamp (host monotonic ns) for the frame whose first packet
  // arrived at buf_ns, or -1 if no matching metadata or no clock fit yet.
  int64_t device_stamp(int64_t buf_ns)
  {
    drain_meta();
    for (auto it = meta.begin(); it != meta.end(); ++it) {
      if (std::llabs(static_cast<long long>(it->ns) - buf_ns) < 1000000LL) {  // NOLINT
        int64_t t = -1;
        const bool ok = clock.add(it->pts, it->stc, it->scr_sof, it->ns, it->sof, &t);
        meta.erase(meta.begin(), it + 1);
        return ok ? t : -1;
      }
    }
    return -1;
  }

  void close_device()
  {
    std::lock_guard<std::mutex> lk(dev_m);
    close_meta();
    if (fd < 0) {
      return;
    }
    if (streaming) {
      v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      xioctl(fd, VIDIOC_STREAMOFF, &type);
      streaming = false;
    }
    for (auto & b : buffers) {
      if (b.start) {
        munmap(b.start, b.length);
      }
    }
    buffers.clear();
    v4l2_requestbuffers req{};
    req.count = 0;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    xioctl(fd, VIDIOC_REQBUFS, &req);
    ::close(fd);
    fd = -1;
  }

  // Caller holds dev_m.
  void apply_controls()
  {
    for (const auto & c : controls) {
      uint32_t id = 0;
      control_id(c.first, &id);
      v4l2_control ctrl{};
      ctrl.id = id;
      ctrl.value = c.second;
      if (xioctl(fd, VIDIOC_S_CTRL, &ctrl) < 0) {
        warn("set " + c.first + "=" + std::to_string(c.second) + " failed: " + strerror(errno));
      }
    }
  }

  void log_controls()
  {
    std::string s;
    for (const auto & c : kControls) {
      v4l2_control ctrl{};
      ctrl.id = c.second;
      if (xioctl(fd, VIDIOC_G_CTRL, &ctrl) == 0) {
        s += c.first + "=" + std::to_string(ctrl.value) + " ";
      }
    }
    info("controls: " + s);
  }

  // ------------------------------------------------------- capture thread
  // Only dequeues, stamps (it must see every frame: the device-clock fit
  // needs every SCR sample), copies the bitstream into the one-slot mailbox
  // and requeues the V4L2 buffer at once.
  void capture_loop()
  {
    Packet spare;
    while (running) {
      if (fd < 0) {
        try {
          open_device();
        } catch (const std::exception & e) {
          error(std::string(e.what()) + "; retrying in " + std::to_string(p.reopen_delay_s) + " s");
          close_device();
          std::this_thread::sleep_for(std::chrono::duration<double>(p.reopen_delay_s));
          continue;
        }
      }
      pollfd pfd{fd, POLLIN, 0};
      const int pr = poll(&pfd, 1, 1000);
      if (pr < 0 && errno == EINTR) {
        continue;
      }
      if (!running) {
        break;
      }
      if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP))) {
        error("no frame within 1 s (poll=" + std::to_string(pr) + "); reopening device");
        reopen();
        continue;
      }
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) {
        if (errno == EAGAIN) {
          continue;
        }
        error(std::string("VIDIOC_DQBUF: ") + strerror(errno) + "; reopening device");
        reopen();
        continue;
      }

      // Stamp, best source first: device PTS (frame start, camera clock)
      // mapped to host time via SCR; V4L2 buffer time (USB arrival of the
      // first packet); host time at dequeue.
      const int64_t now_mono = clock_ns(CLOCK_MONOTONIC);
      const int64_t now_rt = clock_ns(CLOCK_REALTIME);
      int64_t t_ns = now_mono;
      StampSource src = StampSource::kDequeue;
      bool hold = false;
      if ((b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
        const int64_t buf_ns = static_cast<int64_t>(b.timestamp.tv_sec) * 1000000000LL +
          static_cast<int64_t>(b.timestamp.tv_usec) * 1000LL;
        t_ns = buf_ns;
        src = StampSource::kUsbArrival;
        const int64_t dev_ns = device_stamp(buf_ns);
        if (dev_ns > 0) {
          t_ns = dev_ns;
          src = StampSource::kDevicePts;
          fit_seen = true;
          delay_ns.push_back(buf_ns - dev_ns);
          while (delay_ns.size() > 300) {
            delay_ns.pop_front();
          }
        } else if (fit_seen && !delay_ns.empty()) {
          // Fit running but this frame's metadata is missing: frame start =
          // USB arrival minus the median measured delay, so stamps never
          // jump between sources.
          std::vector<int64_t> d(delay_ns.begin(), delay_ns.end());
          std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
          t_ns = buf_ns - d[d.size() / 2];
          src = StampSource::kDevicePts;
          ++n_meta_miss;
        } else if (mfd >= 0 && ++warmup_frames <= kWarmupFrames) {
          // Before the FIRST clock fit only: USB-arrival stamps would jump
          // back ~36 ms when the fit lands. Hold.
          hold = true;
          ++n_held;
        }
      }
      if (!hold && static_cast<int>(src) != stamp_src.load()) {
        if (src == StampSource::kDevicePts) {
          clock_mhz = clock.rate_hz() * 1e-6;
          char buf[64];
          std::snprintf(buf, sizeof(buf), ", device clock %.6f MHz", clock_mhz.load());
          info(std::string("stamp source: ") + toString(src) + buf);
        } else {
          info(std::string("stamp source: ") + toString(src));
        }
        stamp_src = static_cast<int>(src);
      }

      const bool bad = b.flags & V4L2_BUF_FLAG_ERROR;
      if (!hold && !bad) {
        const int64_t offset_ns = static_cast<int64_t>(p.stamp_offset_s * 1e9);
        spare.mono_ns = t_ns + offset_ns;
        spare.realtime_ns = now_rt - (now_mono - t_ns) + offset_ns;
        spare.src = src;
        spare.number = ++number;
        spare.bytes = b.bytesused;
        if (spare.data.size() < spare.bytes) {
          spare.data.resize(spare.bytes);
        }
        std::memcpy(spare.data.data(), buffers[b.index].start, spare.bytes);
      }
      if (xioctl(fd, VIDIOC_QBUF, &b) < 0) {
        error(std::string("VIDIOC_QBUF: ") + strerror(errno) + "; reopening device");
        reopen();
        continue;
      }
      if (bad) {
        ++n_bad;
      } else if (!hold) {
        ++n_captured;
        mailbox.put(spare);
      }
    }
  }

  void reopen()
  {
    close_device();
    ++n_reopen;
    std::this_thread::sleep_for(std::chrono::duration<double>(p.reopen_delay_s));
  }

  // ------------------------------------------------------------- decode
  void bad_frame(const std::string & why)
  {
    ++n_bad;
    const auto now = std::chrono::steady_clock::now();
    if (now - last_bad_log > std::chrono::seconds(5)) {
      warn(why);
      last_bad_log = now;
    }
  }

  bool decode_mjpeg(const uint8_t * data, size_t size, Image & l, Image & r)
  {
    if (setjmp(jerr.jump)) {
      jpeg_abort_decompress(&jpeg);
      bad_frame(std::string("bad JPEG frame: ") + jerr.msg);
      return false;
    }
    jpeg_mem_src(&jpeg, data, size);
    jpeg_read_header(&jpeg, TRUE);
    jpeg.out_color_space = JCS_EXT_BGR;
    jpeg_start_decompress(&jpeg);
    if (static_cast<int>(jpeg.output_width) != p.width ||
      static_cast<int>(jpeg.output_height) != p.height)
    {
      jpeg_abort_decompress(&jpeg);
      bad_frame(
        "JPEG is " + std::to_string(jpeg.output_width) + "x" +
        std::to_string(jpeg.output_height));
      return false;
    }
    row.resize(static_cast<size_t>(p.width) * 3);
    const size_t half = static_cast<size_t>(eye_w) * 3;
    while (jpeg.output_scanline < jpeg.output_height) {
      const size_t y = jpeg.output_scanline;
      JSAMPROW rows[1] = {row.data()};
      jpeg_read_scanlines(&jpeg, rows, 1);
      std::memcpy(&l.data[y * half], row.data(), half);
      std::memcpy(&r.data[y * half], row.data() + half, half);
    }
    jpeg_finish_decompress(&jpeg);
    return true;
  }

  void decode_yuyv(const uint8_t * data, Image & l, Image & r)
  {
    // BT.601 FULL range (JFIF), matching the MJPEG path: this unit's YUYV
    // is full range although uvcvideo reports limited.
    for (int y = 0; y < p.height; ++y) {
      const uint8_t * s = data + static_cast<size_t>(y) * bytesperline;
      for (int x = 0; x < p.width; x += 2) {
        const int u = s[1] - 128, v = s[3] - 128;
        const int rv = 359 * v + 128, gv = -88 * u - 183 * v + 128, bv = 454 * u + 128;
        for (int k = 0; k < 2; ++k) {
          const int c = 256 * s[2 * k];
          const int px = x + k;
          Image & dst = px < eye_w ? l : r;
          uint8_t * o = &dst.data[(static_cast<size_t>(y) * eye_w + (px % eye_w)) * 3];
          o[0] = clamp8((c + bv) >> 8);
          o[1] = clamp8((c + gv) >> 8);
          o[2] = clamp8((c + rv) >> 8);
        }
        s += 4;
      }
    }
  }
};

// ---------------------------------------------------------------- Camera
Camera::Camera() = default;

Camera::~Camera() {close();}

Status Camera::open(const InitParams & params)
{
  if (impl_) {
    return Status::kAlreadyOpen;
  }
  auto m = std::make_unique<Impl>();
  m->p = params;
  m->log = params.log ? params.log : default_log;
  auto & p = m->p;

  auto mode = kStereoModes.find({p.width, p.height});
  if (mode == kStereoModes.end()) {
    m->error(
      "not a stereo mode: " + std::to_string(p.width) + "x" + std::to_string(p.height) +
      " (valid: 2560x720, 1280x480, 1280x360)");
    return Status::kInvalidArgument;
  }
  auto fmt = mode->second.find(p.fourcc);
  if (fmt == mode->second.end()) {
    m->error("fourcc must be MJPG or YUYV");
    return Status::kInvalidArgument;
  }
  if (p.fps <= 0 || p.fps > fmt->second) {
    m->error(
      p.fourcc + " " + std::to_string(p.width) + "x" + std::to_string(p.height) +
      " supports at most " + std::to_string(fmt->second) + " fps");
    return Status::kInvalidArgument;
  }
  for (const auto & c : p.controls) {
    uint32_t id;
    if (!control_id(c.first, &id)) {
      m->error("unknown control " + c.first);
      return Status::kInvalidArgument;
    }
  }
  m->controls = p.controls;
  m->eye_w = p.width / 2;

  // Calibration: both eyes or none.
  const bool any = !p.left_calibration.empty() || !p.right_calibration.empty();
  if (any) {
    try {
      m->calib.left = loadCalibration(p.left_calibration);
      m->calib.right = loadCalibration(p.right_calibration);
      for (const auto * c : {&m->calib.left, &m->calib.right}) {
        if (static_cast<int>(c->width) != m->eye_w || static_cast<int>(c->height) != p.height) {
          throw std::runtime_error(
                  "calibration " + c->name + " is for " + std::to_string(c->width) + "x" +
                  std::to_string(c->height) + " but the stream is " + std::to_string(m->eye_w) +
                  "x" + std::to_string(p.height) +
                  " per eye. Each resolution has a different field of view; calibrate this mode.");
        }
      }
      m->model_l = std::make_unique<PinholeModel>(m->calib.left);
      m->model_r = std::make_unique<PinholeModel>(m->calib.right);
      m->calibrated = true;
      char buf[160];
      std::snprintf(
        buf, sizeof(buf), "calibration loaded: %s, baseline from right P %.2f mm",
        m->calib.left.distortion_model.c_str(), m->calib.baseline() * 1e3);
      m->info(buf);
    } catch (const std::exception & e) {
      m->error(e.what());
      return Status::kNotCalibrated;
    }
  } else {
    m->warn("no calibration: rectified images and depth are disabled");
  }

  m->jerr.pub.error_exit = jpeg_error_exit;
  m->jpeg.err = jpeg_std_error(&m->jerr.pub);
  m->jerr.pub.error_exit = jpeg_error_exit;
  m->jerr.pub.emit_message = jpeg_silent;  // corrupt-data warnings are per frame
  jpeg_create_decompress(&m->jpeg);
  m->jpeg_ready = true;

  // First open on the caller's thread so a missing device is reported now.
  try {
    m->open_device();
  } catch (const std::exception & e) {
    m->error(e.what());
    m->close_device();
    jpeg_destroy_decompress(&m->jpeg);
    return Status::kDeviceError;
  }
  m->running = true;
  Impl * raw = m.get();
  m->capture = std::thread([raw] {raw->capture_loop();});
  impl_ = std::move(m);
  return Status::kOk;
}

void Camera::close()
{
  if (!impl_) {
    return;
  }
  impl_->running = false;
  impl_->mailbox.stop();
  if (impl_->capture.joinable()) {
    impl_->capture.join();
  }
  impl_->close_device();
  impl_->depth.reset();
  if (impl_->jpeg_ready) {
    jpeg_destroy_decompress(&impl_->jpeg);
  }
  impl_.reset();
}

bool Camera::isOpened() const {return impl_ != nullptr;}

Status Camera::grab(Frame & f, const GrabParams & gp, int timeout_ms)
{
  if (!impl_) {
    return Status::kNotOpen;
  }
  auto & m = *impl_;
  if (!m.mailbox.take_for(m.pkt, std::chrono::milliseconds(std::max(0, timeout_ms)))) {
    return Status::kTimeout;
  }
  f.frame_number = m.pkt.number;
  f.stamp_mono_ns = m.pkt.mono_ns;
  f.stamp_realtime_ns = m.pkt.realtime_ns;
  f.stamp_source = m.pkt.src;
  alloc(f.left, m.eye_w, m.p.height);
  alloc(f.right, m.eye_w, m.p.height);
  bool ok;
  if (m.p.fourcc == "MJPG") {
    ok = m.decode_mjpeg(m.pkt.data.data(), m.pkt.bytes, f.left, f.right);
  } else {
    ok = m.pkt.bytes >= static_cast<size_t>(m.bytesperline) * m.p.height;
    if (ok) {
      m.decode_yuyv(m.pkt.data.data(), f.left, f.right);
    } else {
      m.bad_frame("short YUYV frame");
    }
  }
  if (!ok) {
    return Status::kBadFrame;
  }
  ++m.n_grabbed;

  f.left_rect.data.clear();
  f.right_rect.data.clear();
  if (m.calibrated && gp.rectify_left) {
    alloc(f.left_rect, m.eye_w, m.p.height);
    m.model_l->rectifyImage(f.left.data.data(), f.left_rect.data.data());
  }
  if (m.calibrated && gp.rectify_right) {
    alloc(f.right_rect, m.eye_w, m.p.height);
    m.model_r->rectifyImage(f.right.data.data(), f.right_rect.data.data());
  }

  f.has_depth = false;
  if ((gp.depth || gp.disparity || gp.cloud) && !m.depth_failed) {
    try {
      if (!m.depth) {
        if (!m.calibrated) {
          throw std::runtime_error("no calibration");
        }
        m.depth = std::make_unique<DepthEngine>(m.calib, m.p.depth);
        char buf[200];
        std::snprintf(
          buf, sizeof(buf), "GPU depth on %s: libSGM %d paths, disparity %d (min range %.2f m)",
          m.depth->deviceName().c_str(), m.p.depth.paths, m.p.depth.disparity_size,
          m.depth->minRange());
        m.info(buf);
      }
      m.depth->compute(f.left, f.right, gp.depth, gp.disparity, gp.cloud, &f.depth);
      f.has_depth = true;
    } catch (const std::exception & e) {
      m.error(std::string("GPU depth off: ") + e.what());
      m.depth_failed = true;
      m.depth.reset();
    }
  }
  return Status::kOk;
}

const StereoCalibration & Camera::calibration() const
{
  static const StereoCalibration empty{};
  return impl_ ? impl_->calib : empty;
}

bool Camera::calibrated() const {return impl_ && impl_->calibrated;}

const DepthEngine * Camera::depthEngine() const {return impl_ ? impl_->depth.get() : nullptr;}

Status Camera::setControl(const std::string & name, int value)
{
  if (!impl_) {
    return Status::kNotOpen;
  }
  uint32_t id;
  if (!control_id(name, &id)) {
    return Status::kInvalidArgument;
  }
  std::lock_guard<std::mutex> lk(impl_->dev_m);
  // Remember it, so a reopen re-applies it.
  auto & cs = impl_->controls;
  auto it = std::find_if(cs.begin(), cs.end(), [&](const auto & c) {return c.first == name;});
  if (it != cs.end()) {
    it->second = value;
  } else {
    cs.emplace_back(name, value);
  }
  if (impl_->fd < 0) {
    return Status::kOk;  // applied at the next open
  }
  v4l2_control ctrl{};
  ctrl.id = id;
  ctrl.value = value;
  return xioctl(impl_->fd, VIDIOC_S_CTRL, &ctrl) == 0 ? Status::kOk : Status::kDeviceError;
}

Status Camera::queryControl(const std::string & name, ControlInfo * info) const
{
  if (!impl_) {
    return Status::kNotOpen;
  }
  uint32_t id;
  if (!control_id(name, &id) || !info) {
    return Status::kInvalidArgument;
  }
  std::lock_guard<std::mutex> lk(impl_->dev_m);
  if (impl_->fd < 0) {
    return Status::kDeviceError;
  }
  v4l2_queryctrl q{};
  q.id = id;
  if (xioctl(impl_->fd, VIDIOC_QUERYCTRL, &q) != 0 || (q.flags & V4L2_CTRL_FLAG_DISABLED)) {
    return Status::kDeviceError;
  }
  ControlInfo ci;
  ci.name = name;
  ci.minimum = q.minimum;
  ci.maximum = q.maximum;
  ci.step = q.step > 0 ? q.step : 1;
  ci.default_value = q.default_value;
  ci.is_boolean = q.type == V4L2_CTRL_TYPE_BOOLEAN;
  ci.is_menu = q.type == V4L2_CTRL_TYPE_MENU;
  ci.inactive = (q.flags & (V4L2_CTRL_FLAG_INACTIVE | V4L2_CTRL_FLAG_READ_ONLY)) != 0;
  if (ci.is_menu) {
    for (int i = q.minimum; i <= q.maximum; ++i) {
      v4l2_querymenu m{};
      m.id = id;
      m.index = static_cast<uint32_t>(i);
      ci.menu_items.emplace_back(
        xioctl(impl_->fd, VIDIOC_QUERYMENU, &m) == 0 ? reinterpret_cast<const char *>(m.name) : "");
    }
  }
  *info = ci;
  return Status::kOk;
}

Status Camera::getControl(const std::string & name, int * value) const
{
  if (!impl_) {
    return Status::kNotOpen;
  }
  uint32_t id;
  if (!control_id(name, &id) || !value) {
    return Status::kInvalidArgument;
  }
  std::lock_guard<std::mutex> lk(impl_->dev_m);
  if (impl_->fd < 0) {
    return Status::kDeviceError;
  }
  v4l2_control ctrl{};
  ctrl.id = id;
  if (xioctl(impl_->fd, VIDIOC_G_CTRL, &ctrl) < 0) {
    return Status::kDeviceError;
  }
  *value = ctrl.value;
  return Status::kOk;
}

std::vector<std::string> Camera::controlNames()
{
  std::vector<std::string> n;
  for (const auto & c : kControls) {
    n.push_back(c.first);
  }
  return n;
}

Stats Camera::stats() const
{
  Stats s;
  if (!impl_) {
    return s;
  }
  const auto & m = *impl_;
  s.captured = m.n_captured;
  s.grabbed = m.n_grabbed;
  s.stale_dropped = m.mailbox.dropped();
  s.bad = m.n_bad;
  s.held_warmup = m.n_held;
  s.metadata_misses = m.n_meta_miss;
  s.reopens = m.n_reopen;
  s.stamp_source = static_cast<StampSource>(m.stamp_src.load());
  s.device_clock_mhz = m.clock_mhz;
  return s;
}

const InitParams & Camera::params() const
{
  static const InitParams none{};
  return impl_ ? impl_->p : none;
}

// ------------------------------------------------------------ discovery
std::vector<DeviceInfo> Camera::listDevices()
{
  std::vector<DeviceInfo> out;
  std::map<std::string, std::vector<std::string>> links;  // /dev/videoN -> by-id links
  if (DIR * d = opendir("/dev/v4l/by-id")) {
    while (dirent * e = readdir(d)) {
      if (e->d_name[0] == '.') {
        continue;
      }
      const std::string link = std::string("/dev/v4l/by-id/") + e->d_name;
      char real[PATH_MAX];
      if (realpath(link.c_str(), real)) {
        links[real].push_back(link);
      }
    }
    closedir(d);
  }
  std::vector<std::string> nodes;
  if (DIR * d = opendir("/dev")) {
    while (dirent * e = readdir(d)) {
      if (std::strncmp(e->d_name, "video", 5) == 0) {
        nodes.push_back(std::string("/dev/") + e->d_name);
      }
    }
    closedir(d);
  }
  std::sort(nodes.begin(), nodes.end(), [](const std::string & a, const std::string & b) {
      return std::atoi(a.c_str() + 10) < std::atoi(b.c_str() + 10);
    });
  for (const auto & path : nodes) {
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
      continue;
    }
    v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) {
      ::close(fd);
      continue;
    }
    DeviceInfo di;
    di.path = path;
    di.by_id = links[path];
    std::sort(di.by_id.begin(), di.by_id.end());
    di.card = reinterpret_cast<const char *>(cap.card);
    di.driver = reinterpret_cast<const char *>(cap.driver);
    di.bus = reinterpret_cast<const char *>(cap.bus_info);
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps :
      cap.capabilities;
    di.video_capture = caps & V4L2_CAP_VIDEO_CAPTURE;
    di.metadata_capture = caps & V4L2_CAP_META_CAPTURE;
    if (di.video_capture) {
      v4l2_fmtdesc fd_desc{};
      fd_desc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      for (fd_desc.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fd_desc) == 0; ++fd_desc.index) {
        v4l2_frmsizeenum fs{};
        fs.pixel_format = fd_desc.pixelformat;
        for (fs.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fs) == 0; ++fs.index) {
          if (fs.type != V4L2_FRMSIZE_TYPE_DISCRETE) {
            break;
          }
          const int w = fs.discrete.width, h = fs.discrete.height;
          int best = 0;
          v4l2_frmivalenum fi{};
          fi.pixel_format = fs.pixel_format;
          fi.width = w;
          fi.height = h;
          for (fi.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &fi) == 0; ++fi.index) {
            if (fi.type == V4L2_FRMIVAL_TYPE_DISCRETE && fi.discrete.numerator) {
              best = std::max(best, static_cast<int>(fi.discrete.denominator /
                fi.discrete.numerator));
            }
          }
          const std::string fc = fourcc_str(fd_desc.pixelformat);
          di.modes.push_back(fc + " " + std::to_string(w) + "x" + std::to_string(h) + "@" +
            std::to_string(best));
          auto m = kStereoModes.find({w, h});
          if (m != kStereoModes.end() && m->second.count(fc)) {
            di.okkhi = true;
          }
        }
      }
    }
    ::close(fd);
    out.push_back(std::move(di));
  }
  return out;
}

}  // namespace okkhi

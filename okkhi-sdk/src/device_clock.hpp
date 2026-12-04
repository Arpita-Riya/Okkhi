// Internal: UVC device clock (STC) to host CLOCK_MONOTONIC, from the okkhi node.
#ifndef OKKHI_SDK__DEVICE_CLOCK_HPP_
#define OKKHI_SDK__DEVICE_CLOCK_HPP_

#include <cstdint>
#include <deque>

namespace okkhi
{

// Maps the camera's UVC source clock (STC, 48 MHz on okkhi) to host
// CLOCK_MONOTONIC. Each frame's first payload header carries the PTS (device
// time when raw frame capture began) and an SCR sample (STC + the USB SOF at
// which it was taken). The metadata node gives the host time and host SOF
// at which that payload arrived, so host_time(STC) = arrival -
// (host SOF - SCR SOF) ms. A least-squares line over a sliding window fits
// rate and offset; the 1 ms SOF quantisation averages out.
class DeviceClock
{
public:
  void reset()
  {
    samples_.clear();
    stc_.reset();
    fit_ok_ = false;
  }

  // Returns false until enough samples are collected for a fit.
  bool add(uint32_t pts, uint32_t stc, uint16_t scr_sof, int64_t arrival_ns, uint16_t host_sof,
    int64_t * pts_host_ns)
  {
    // PTS precedes the SCR sample by about one frame: unwrap it relative to
    // the unwrapped STC so the two never land on different 2^32 epochs.
    const int64_t stc_u = stc_.unwrap(stc);
    const int64_t pts_u = stc_u - static_cast<int64_t>(static_cast<uint32_t>(stc - pts));
    const int sof_delay_ms = ((host_sof & 0x7ff) - (scr_sof & 0x7ff) + 2048) % 2048;
    if (sof_delay_ms > 50) {
      return fit_ok_ && map(pts_u, pts_host_ns);  // implausible SOF pair: skip sample
    }
    samples_.push_back({stc_u, arrival_ns - sof_delay_ms * 1000000LL});
    while (samples_.size() > kWindow) {
      samples_.pop_front();
    }
    fit();
    return fit_ok_ && map(pts_u, pts_host_ns);
  }

  double rate_hz() const {return 1.0 / slope_s_per_tick_;}

private:
  struct Unwrap
  {
    bool init{false};
    uint32_t last{0};
    int64_t high{0};
    void reset() {init = false; high = 0;}
    int64_t unwrap(uint32_t v)
    {
      if (init && v < last && last - v > 0x80000000u) {
        high += (int64_t{1} << 32);
      }
      init = true;
      last = v;
      return high + v;
    }
  };
  struct Sample { int64_t stc; int64_t host_ns; };
  static constexpr size_t kWindow = 300;  // 10 s at 30 fps
  static constexpr size_t kMinSamples = 30;

  void fit()
  {
    fit_ok_ = false;
    if (samples_.size() < kMinSamples) {
      return;
    }
    const auto & o = samples_.front();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const double n = static_cast<double>(samples_.size());
    for (const auto & s : samples_) {
      const double x = static_cast<double>(s.stc - o.stc);
      const double y = static_cast<double>(s.host_ns - o.host_ns) * 1e-9;
      sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const double den = n * sxx - sx * sx;
    if (den <= 0) {
      return;
    }
    const double slope = (n * sxy - sx * sy) / den;
    // Plausible UVC clocks: 1 kHz .. 1 GHz.
    if (!(slope > 1e-9 && slope < 1e-3)) {
      return;
    }
    slope_s_per_tick_ = slope;
    origin_stc_ = o.stc;
    origin_ns_ = o.host_ns;
    intercept_s_ = (sy - slope * sx) / n;
    fit_ok_ = true;
  }

  bool map(int64_t stc_u, int64_t * host_ns) const
  {
    const double x = static_cast<double>(stc_u - origin_stc_);
    *host_ns = origin_ns_ + static_cast<int64_t>((intercept_s_ + slope_s_per_tick_ * x) * 1e9);
    return true;
  }

  std::deque<Sample> samples_;
  Unwrap stc_;
  bool fit_ok_{false};
  double slope_s_per_tick_{1.0 / 48e6}, intercept_s_{0};
  int64_t origin_stc_{0}, origin_ns_{0};
};

}  // namespace okkhi

#endif  // OKKHI_SDK__DEVICE_CLOCK_HPP_

// okkhi 3D objects: depth lifting and Kalman tracking of detections.
// See include/okkhi_sdk/detector.hpp. No TensorRT here (part of libokkhi).
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "okkhi_sdk/detector.hpp"

namespace okkhi
{

void lift3d(
  std::vector<Detection> * dets, const std::vector<float> & depth, int width, int height,
  const StereoGeometry & g, int min_u)
{
  if (depth.size() != static_cast<size_t>(width) * height) {
    return;
  }
  std::vector<float> v;
  for (auto & d : *dets) {
    d.has_3d = false;
    const float cx = 0.5f * (d.x1 + d.x2), cy = 0.5f * (d.y1 + d.y2);
    const float hw = 0.25f * (d.x2 - d.x1), hh = 0.25f * (d.y2 - d.y1);
    const int u0 = std::max(0, static_cast<int>(cx - hw)), u1 = std::min(width, static_cast<int>(cx + hw) + 1);
    const int v0 = std::max(0, static_cast<int>(cy - hh)), v1 = std::min(height, static_cast<int>(cy + hh) + 1);
    d.edge = u0 < min_u;
    if (d.edge) {
      d.depth_valid_fraction = 0.0f;
      continue;
    }
    v.clear();
    int total = 0;
    for (int r = v0; r < v1; ++r) {
      const float * row = depth.data() + static_cast<size_t>(r) * width;
      for (int c = u0; c < u1; ++c) {
        ++total;
        if (std::isfinite(row[c]) && row[c] > 0) {
          v.push_back(row[c]);
        }
      }
    }
    d.depth_valid_fraction = total ? static_cast<float>(v.size()) / total : 0.0f;
    if (v.size() < 20 || d.depth_valid_fraction < 0.2f) {
      continue;
    }
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    const float z = v[v.size() / 2];
    d.z = z;
    d.x = (cx - g.cx) * z / g.fx;
    d.y = (cy - g.cy) * z / g.fy;
    d.distance = std::sqrt(d.x * d.x + d.y * d.y + z * z);
    d.width_m = (d.x2 - d.x1) * z / g.fx;
    d.height_m = (d.y2 - d.y1) * z / g.fy;
    d.has_3d = true;
  }
}

// ---------------------------------------------------------------- tracker

namespace
{

// Constant-velocity Kalman filter, one axis at a time (x, y, z are
// independent): state (p, v), covariance 2x2.
struct Axis
{
  float p{0}, v{0};
  float P00{1}, P01{0}, P11{1};
  void predict(float dt, float q)
  {
    p += v * dt;
    // Q for white-noise acceleration q (std, m/s^2).
    const float q2 = q * q, dt2 = dt * dt;
    const float n00 = P00 + dt * (2 * P01 + dt * P11) + 0.25f * dt2 * dt2 * q2;
    const float n01 = P01 + dt * P11 + 0.5f * dt * dt2 * q2;
    const float n11 = P11 + dt2 * q2;
    P00 = n00;
    P01 = n01;
    P11 = n11;
  }
  void update(float z, float r)
  {
    const float s = P00 + r * r;
    const float k0 = P00 / s, k1 = P01 / s;
    const float e = z - p;
    p += k0 * e;
    v += k1 * e;
    const float n00 = (1 - k0) * P00, n01 = (1 - k0) * P01, n11 = P11 - k1 * P01;
    P00 = n00;
    P01 = n01;
    P11 = n11;
  }
};

struct Track
{
  int id, class_id;
  bool has_3d;
  std::array<Axis, 3> ax;
  Detection last;          // smoothed box, label, score
  int age{1}, missed{0}, hits{1};
};

float box_iou(const Detection & a, const Detection & b)
{
  const float ix = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float iy = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = ix * iy;
  const float u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return u > 0 ? inter / u : 0.0f;
}

}  // namespace

struct ObjectTracker::Impl
{
  Params p;
  std::vector<Track> tracks;
  int next_id{1};
  int64_t last_ns{0};
};

ObjectTracker::ObjectTracker()
: ObjectTracker(Params{}) {}

ObjectTracker::ObjectTracker(const Params & p)
: impl_(std::make_shared<Impl>())
{
  impl_->p = p;
}

void ObjectTracker::reset()
{
  impl_->tracks.clear();
  impl_->last_ns = 0;
}

void ObjectTracker::setScores(float start_score, float keep_score)
{
  impl_->p.start_score = start_score;
  impl_->p.keep_score = std::min(keep_score, start_score);
}

void ObjectTracker::update(std::vector<Detection> * dets, int64_t stamp_ns)
{
  auto & m = *impl_;
  const float dt = m.last_ns ? std::clamp((stamp_ns - m.last_ns) * 1e-9f, 1e-3f, 1.0f) : 0.033f;
  m.last_ns = stamp_ns;
  // Weak detections only extend existing tracks.
  dets->erase(std::remove_if(dets->begin(), dets->end(),
    [&](const Detection & d) {return d.score < m.p.keep_score;}), dets->end());
  for (auto & t : m.tracks) {
    if (t.has_3d) {
      for (auto & a : t.ax) {
        a.predict(dt, m.p.process_noise);
      }
    }
  }
  // Greedy association: all (track, detection) pairs of the same class
  // scored by 3D distance (or 1 - IoU without depth), best first.
  struct Pair {float cost; int t, d;};
  std::vector<Pair> pairs;
  for (int ti = 0; ti < static_cast<int>(m.tracks.size()); ++ti) {
    const auto & t = m.tracks[ti];
    for (int di = 0; di < static_cast<int>(dets->size()); ++di) {
      const auto & d = (*dets)[di];
      if (d.class_id != t.class_id) {
        continue;
      }
      const float o = box_iou(t.last, d);
      if (t.has_3d && d.has_3d) {
        const float dx = d.x - t.ax[0].p, dy = d.y - t.ax[1].p, dz = d.z - t.ax[2].p;
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        // Gate grows with range (stereo noise ~ z^2) and with time unseen.
        const float gate = m.p.max_match_distance * std::max(1.0f, d.z * 0.5f) *
          (1.0f + 0.3f * t.missed);
        if (dist < gate || o >= 0.5f) {
          pairs.push_back({std::min(dist / gate, 1.0f - o), ti, di});
        }
      } else if (o >= m.p.min_iou) {
        pairs.push_back({1.0f - o, ti, di});
      }
    }
  }
  std::sort(pairs.begin(), pairs.end(), [](const Pair & a, const Pair & b) {return a.cost < b.cost;});
  std::vector<char> t_used(m.tracks.size(), 0), d_used(dets->size(), 0);
  const float k = m.p.box_alpha;
  auto init_axes = [&](Track & t, const Detection & d) {
      const float r = m.p.measurement_noise * std::max(1.0f, d.z * d.z);
      t.ax[0] = Axis{d.x, 0, r * r, 0, 1};
      t.ax[1] = Axis{d.y, 0, r * r, 0, 1};
      t.ax[2] = Axis{d.z, 0, r * r, 0, 1};
      t.has_3d = true;
    };
  for (const auto & pr : pairs) {
    if (t_used[pr.t] || d_used[pr.d]) {
      continue;
    }
    t_used[pr.t] = d_used[pr.d] = 1;
    auto & t = m.tracks[pr.t];
    const auto & d = (*dets)[pr.d];
    if (d.has_3d) {
      if (!t.has_3d) {
        init_axes(t, d);
      } else {
        const float r = m.p.measurement_noise * std::max(1.0f, d.z * d.z);
        t.ax[0].update(d.x, r);
        t.ax[1].update(d.y, r);
        t.ax[2].update(d.z, r);
      }
    }
    Detection sm = d;
    sm.x1 = t.last.x1 + k * (d.x1 - t.last.x1);
    sm.y1 = t.last.y1 + k * (d.y1 - t.last.y1);
    sm.x2 = t.last.x2 + k * (d.x2 - t.last.x2);
    sm.y2 = t.last.y2 + k * (d.y2 - t.last.y2);
    sm.score = t.last.score + 0.3f * (d.score - t.last.score);
    t.last = sm;
    ++t.age;
    ++t.hits;
    t.missed = 0;
  }
  for (size_t ti = 0; ti < m.tracks.size(); ++ti) {
    if (!t_used[ti]) {
      ++m.tracks[ti].missed;
      ++m.tracks[ti].age;
    }
  }
  // Unconfirmed tracks die on their first miss; confirmed ones coast.
  m.tracks.erase(std::remove_if(m.tracks.begin(), m.tracks.end(),
    [&](const Track & t) {
      return (t.hits < m.p.min_hits && t.missed > 0) ||
             t.missed > std::max(m.p.max_missed, m.p.coast_frames);
    }), m.tracks.end());
  for (size_t di = 0; di < dets->size(); ++di) {
    const auto & d = (*dets)[di];
    if (d_used[di] || d.score < m.p.start_score) {
      continue;
    }
    Track t;
    t.id = -1;   // numbered on confirmation, so ids count real objects
    t.class_id = d.class_id;
    t.has_3d = false;
    if (d.has_3d) {
      init_axes(t, d);
    }
    t.last = d;
    m.tracks.push_back(t);
  }
  // Output: confirmed tracks seen now, or coasting within coast_frames.
  std::vector<Detection> out;
  for (auto & t : m.tracks) {
    if (t.hits >= m.p.min_hits && t.id < 0) {
      t.id = m.next_id++;
    }
    if (t.hits < m.p.min_hits || t.missed > m.p.coast_frames) {
      continue;
    }
    Detection o = t.last;
    o.track_id = t.id;
    o.predicted = t.missed > 0;
    o.has_3d = t.has_3d && !t.last.edge;
    if (o.has_3d) {
      o.x = t.ax[0].p;
      o.y = t.ax[1].p;
      o.z = t.ax[2].p;
      o.distance = std::sqrt(o.x * o.x + o.y * o.y + o.z * o.z);
    }
    out.push_back(o);
  }
  *dets = std::move(out);
}

std::vector<ObjectTracker::TrackState> ObjectTracker::tracks() const
{
  std::vector<TrackState> out;
  for (const auto & t : impl_->tracks) {
    out.push_back({t.id, t.class_id, t.ax[0].p, t.ax[1].p, t.ax[2].p, t.ax[0].v, t.ax[1].v,
      t.ax[2].v, t.age, t.missed, t.hits});
  }
  return out;
}

}  // namespace okkhi

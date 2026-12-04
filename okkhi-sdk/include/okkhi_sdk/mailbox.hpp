// Single-slot mailbox: the producer always overwrites, the consumer always
// gets the newest item. Older unconsumed items are discarded and counted.
// Items are swapped, not copied, so their buffers are reused.
#ifndef OKKHI_SDK__MAILBOX_HPP_
#define OKKHI_SDK__MAILBOX_HPP_

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>

namespace okkhi
{

template<typename T>
class Mailbox
{
public:
  // Swaps `item` into the slot. Afterwards `item` holds the previous slot
  // contents (an old, discarded item or an empty spare) for buffer reuse.
  // Returns true if an unconsumed item was discarded.
  bool put(T & item)
  {
    bool dropped;
    {
      std::lock_guard<std::mutex> lk(m_);
      using std::swap;
      swap(slot_, item);
      dropped = full_;
      full_ = true;
      if (dropped) {
        ++dropped_;
      }
    }
    cv_.notify_one();
    return dropped;
  }

  // Waits until an item is available or stop() is called. Swaps the newest
  // item into `item`. Returns false on stop.
  bool take(T & item)
  {
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait(lk, [this] {return full_ || stopped_;});
    if (!full_) {
      return false;
    }
    using std::swap;
    swap(slot_, item);
    full_ = false;
    return true;
  }

  // As take(), but gives up after `timeout`. Returns false on timeout or
  // stop; `item` is unchanged then.
  template<typename Rep, typename Period>
  bool take_for(T & item, std::chrono::duration<Rep, Period> timeout)
  {
    std::unique_lock<std::mutex> lk(m_);
    if (!cv_.wait_for(lk, timeout, [this] {return full_ || stopped_;}) || !full_) {
      return false;
    }
    using std::swap;
    swap(slot_, item);
    full_ = false;
    return true;
  }

  void stop()
  {
    {
      std::lock_guard<std::mutex> lk(m_);
      stopped_ = true;
    }
    cv_.notify_all();
  }

  void restart()
  {
    std::lock_guard<std::mutex> lk(m_);
    stopped_ = false;
  }

  uint64_t dropped() const
  {
    std::lock_guard<std::mutex> lk(m_);
    return dropped_;
  }

private:
  mutable std::mutex m_;
  std::condition_variable cv_;
  T slot_ = T();
  bool full_{false};
  bool stopped_{false};
  uint64_t dropped_{0};
};

}  // namespace okkhi

#endif  // OKKHI_SDK__MAILBOX_HPP_

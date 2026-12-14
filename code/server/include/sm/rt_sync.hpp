// Lock-free exchange with the 1 kHz control callback (adapted from the lab's earlier FR3 torque server):
//  * SeqLock<T>: one writer (the control loop), any readers; the writer never blocks or allocates.
//  * SpscQueue<T, N>: bounded single-producer / single-consumer ring; push / pop never block.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace sm {

inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

template <typename T>
class SeqLock {
  static_assert(std::is_trivially_copyable_v<T>, "SeqLock payload must be trivially copyable");
  static constexpr size_t kWords = (sizeof(T) + sizeof(uint64_t) - 1) / sizeof(uint64_t);

 public:
  SeqLock() {
    for (auto& w : words_) w.store(0, std::memory_order_relaxed);
  }
  void store(const T& value) noexcept {
    uint64_t tmp[kWords] = {};
    std::memcpy(tmp, &value, sizeof(T));
    const uint64_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (size_t i = 0; i < kWords; ++i) words_[i].store(tmp[i], std::memory_order_relaxed);
    seq_.store(s + 2, std::memory_order_release);
  }
  bool tryLoad(T* out) const noexcept {
    const uint64_t s1 = seq_.load(std::memory_order_acquire);
    if (s1 & 1u) return false;
    uint64_t tmp[kWords];
    for (size_t i = 0; i < kWords; ++i) tmp[i] = words_[i].load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (seq_.load(std::memory_order_relaxed) != s1) return false;
    std::memcpy(out, tmp, sizeof(T));
    return true;
  }
  T load() const noexcept {
    T out;
    while (!tryLoad(&out)) cpuRelax();
    return out;
  }
  uint64_t version() const noexcept { return seq_.load(std::memory_order_acquire) / 2; }

 private:
  std::atomic<uint64_t> seq_{0};
  std::array<std::atomic<uint64_t>, kWords> words_;
};

template <typename T, size_t N>
class SpscQueue {
  static_assert(N >= 2, "capacity must be >= 2");

 public:
  bool push(const T& v) noexcept {
    const size_t h = head_.load(std::memory_order_relaxed), n = (h + 1) % N;
    if (n == tail_.load(std::memory_order_acquire)) return false;
    buf_[h] = v;
    head_.store(n, std::memory_order_release);
    return true;
  }
  bool pop(T* out) noexcept {
    const size_t t = tail_.load(std::memory_order_relaxed);
    if (t == head_.load(std::memory_order_acquire)) return false;
    *out = buf_[t];
    tail_.store((t + 1) % N, std::memory_order_release);
    return true;
  }

 private:
  std::array<T, N> buf_{};
  std::atomic<size_t> head_{0}, tail_{0};
};

}  // namespace sm

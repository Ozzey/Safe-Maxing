#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>

#include "sm/backend.hpp"

namespace sm {

void GripperWorker::start() {
  run_ = true;
  th_ = std::thread(&GripperWorker::loop, this);
}

void GripperWorker::stop() {
  if (!run_.exchange(false)) return;
  if (th_.joinable()) th_.join();
}

void GripperWorker::loop() {
  double width = 0, max_width = c_.hand_max_width;
  if (b_->read(&width, &max_width)) core_.gripper_width.store(width);
  double current = width > 0.5 * c_.hand_open_width ? 1.0 : -1.0;  // the Hand's state at start
  core_.grip_target.store(current);
  const auto period = std::chrono::microseconds(1000000 / std::max(1, c_.hand_poll_hz));
  while (run_) {
    const double target = core_.grip_target.load();
    if (target != current) {
      core_.gripper_busy.store(true);
      bool ok = false;
      try {
        ok = target > 0 ? b_->move(std::min(c_.hand_open_width, max_width), c_.hand_speed)
                        : b_->grasp(0.0, c_.hand_speed, c_.hand_force, 0.005, c_.hand_eps_outer);
      } catch (const std::exception&) {
        ok = false;
      }
      current = target;
      core_.gripper_ok.store(ok);
      core_.gripper_busy.store(false);
    }
    try {
      if (b_->read(&width, &max_width)) core_.gripper_width.store(width);
    } catch (const std::exception&) {
    }
    std::this_thread::sleep_for(period);
  }
}

namespace {

class MockGripper : public GripperBackend {
 public:
  MockGripper(double max_width, double object_width) : max_(max_width), obj_(object_width), w_(max_width) {}
  bool homing() override { return move(max_, 0.05); }
  bool move(double width, double speed) override { return go(std::min(width, max_), speed); }
  bool grasp(double, double speed, double, double, double eps_outer) override {
    go(obj_, speed);
    return obj_ <= eps_outer;
  }
  bool read(double* width, double* max_width) override {
    std::lock_guard<std::mutex> l(m_);
    *width = w_;
    *max_width = max_;
    return true;
  }

 private:
  bool go(double target, double speed) {
    while (true) {
      {
        std::lock_guard<std::mutex> l(m_);
        const double step = speed * 0.01;
        if (std::abs(target - w_) <= step) {
          w_ = target;
          return true;
        }
        w_ += target > w_ ? step : -step;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  double max_, obj_, w_;
  std::mutex m_;
};

}  // namespace

std::unique_ptr<GripperBackend> makeMockGripper(double max_width, double object_width) {
  return std::make_unique<MockGripper>(max_width, object_width);
}

}  // namespace sm

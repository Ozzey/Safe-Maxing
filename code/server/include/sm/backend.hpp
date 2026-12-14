// The server's threads around the 1 kHz core: UDP (state out, commands in), the gripper, and the two robot backends.
#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>

#include "sm/core.hpp"

namespace sm {

/// Localhost UDP: a sender thread publishes every new state snapshot to network.state_port; a receiver thread
/// validates commands / controls from network.command_port and hands them to the core (lock-free).
class Comm {
 public:
  Comm(Core& core, const Config& c) : core_(core), c_(c) {}
  ~Comm() { stop(); }
  void start();
  void stop();
  bool valid(const CommandPacket& p) const;
  bool valid(const JointCommandPacket& p) const;

 private:
  void sendLoop();
  void recvLoop();
  Core& core_;
  Config c_;
  std::atomic<bool> run_{false};
  std::thread tx_, rx_;
  int tx_fd_ = -1, rx_fd_ = -1;
};

class GripperBackend {
 public:
  virtual ~GripperBackend() = default;
  virtual bool homing() = 0;
  virtual bool move(double width, double speed) = 0;
  virtual bool grasp(double width, double speed, double force, double eps_inner, double eps_outer) = 0;
  virtual bool read(double* width, double* max_width) = 0;
};

/// Runs the core's grip target on the Hand (blocking calls, never on the 1 kHz thread) and publishes its width.
class GripperWorker {
 public:
  GripperWorker(Core& core, const Config& c, std::unique_ptr<GripperBackend> b)
      : core_(core), c_(c), b_(std::move(b)) {}
  ~GripperWorker() { stop(); }
  void start();
  void stop();

 private:
  void loop();
  Core& core_;
  Config c_;
  std::unique_ptr<GripperBackend> b_;
  std::atomic<bool> run_{false};
  std::thread th_;
};

/// A gripper without hardware: the width moves to the target at the commanded speed; a grasp stops at object_width.
std::unique_ptr<GripperBackend> makeMockGripper(double max_width, double object_width);

/// The mock plant: the arm as joint-space rigid body with a constant diagonal inertia, no gravity, no Coriolis
/// (dynamically consistent with what it reports to the controller), HERMES's FK / Jacobian. Not a simulation of the
/// FR3: it exercises the server's code paths, protocol and timing without a robot.
struct MockPlant {
  MockPlant(const Config& c, const Vec7& q0);
  TickIn input(double t) const;
  void step(const Vec7& tau, double h);
  Kinematics kin;
  Vec7 q, dq, m_diag;
  Vec7 last_tau = Vec7::Zero();
  Vec7 friction = Vec7::Zero();  // N m: Coulomb friction with stiction per joint (0: none; diagnostics set it)
};

/// The mock backend's real-time loop (1 kHz, absolute sleeps) until the core is shut down at rest.
int runMock(Core& core, const Config& c, const Vec7& q0);

#ifdef SM_HAVE_LIBFRANKA
/// The real robot: connect, set the collision behaviour, check the TCP against HERMES's FK, run the torque loop.
int runReal(Core& core, const Config& c, const std::string& ip, GripperWorker** gripper_out);
/// Read-only: connect, read one state, print it and the TCP check. Never starts control.
int checkConnection(const Config& c, const std::string& ip);
#endif

void setupRealtimeThread(const Config& c);

}  // namespace sm

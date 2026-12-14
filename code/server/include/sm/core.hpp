// The server's 1 kHz core, shared by the real and the mock backend: the decision clock, the controller, the guards.
//
// Modes (protocol.hpp Mode):
//   Hold      the TCP held at a pose (a persistent reference at rest: the controller with u = 0). The loop starts here.
//   Episode   operational-space decisions (CommandPacket; HACS does not use it): every decision_dt the state is
//             snapshotted (seq k) and published; the decision with seq k is applied at the first tick after it
//             arrives — its reference placement / persistence / posture,
//             then its virtual acceleration (Osc::startDecision, with δ = the ticks since the snapshot). A decision not
//             there budget_s after its snapshot: the raw brake runs for it (−[v, ω]/Δ clamped at brake_bound,
//             counted); max_consecutive_misses in a row → Stopping with FaultCode::Deadline.
//   Stopping  a protective stop: the pose where it starts held (a persistent reference at rest — the controller's
//             damping stops the arm, its caps bound the force) until at rest for rest_decisions, then Hold.
//   Moving    a joint-space min-jerk move (Goto) under joint impedance, then Hold.
//   Fault     NonFinite: the control loop ends (finish = true).
//   Joint     HACS's joint episode (JointCommandPacket, protocol.hpp): a joint reference under the decisions.
// Guards every tick (all modes): a joint at velocity_guard_ratio of its limit, or within position_guard_margin of a
// hard limit → Stopping (fault code kept until ClearFault). The RT path never blocks, allocates or logs.
#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "sm/config.hpp"
#include "sm/osc.hpp"
#include "sm/protocol.hpp"
#include "sm/rt_sync.hpp"

namespace sm {

struct TickIn {
  Measured m;
  Mat4 O_T_EE;
  Vec6 f_ext = Vec6::Zero();
  Vec7 tau_J = Vec7::Zero();  // measured joint torque (libfranka tau_J; the mock: the command)
  // the robot's own state (libfranka RobotState; zeros on the mock): its desired joints / torque, torque derivative,
  // filtered external torque, mode, command success rate, the callback period
  Vec7 q_d = Vec7::Zero(), dq_d = Vec7::Zero(), tau_J_d = Vec7::Zero(), dtau_J = Vec7::Zero(), tau_ext = Vec7::Zero();
  double robot_mode = 0, success_rate = 1, period = 0.001;
  double t = 0;
};

/// The 1 kHz loop's record, every tick: the robot's state, our controller's every term, the command; the joint
/// episode's reference (q_r, its velocity and acceleration; 0 outside it) and the servo tick (2026-12-13). Preallocated,
/// written by the control thread only, as a ring: the newest `rows` ticks are kept. Saved (raw + a JSON header naming
/// the columns): a range of ticks on request (ControlOp::SaveLog: an episode's, float32, by the log writer thread while
/// control runs) and the whole ring after control ends (float64, oldest first).
struct Telemetry {
  static constexpr const char* kFields =
      "t:1 period:1 mode:1 robot_mode:1 success_rate:1 q:7 dq:7 q_d:7 dq_d:7 tau_J:7 tau_J_d:7 dtau_J:7 tau_ext:7 "
      "f_ext:6 coriolis:7 tcp_pos:3 tcp_quat:4 tcp_v:3 tcp_w:3 ref_pos:3 ref_quat:4 ref_v:3 ref_w:3 e:6 ed:6 f_ff:6 "
      "f_fb:6 tau_task:7 tau_null:7 tau_req:7 tau_cmd:7 lam_diag:6 M_diag:7 clamped:1 limited:1 q_r:7 dq_r:7 ddq_r:7 "
      "q_c:7 tick:1";
  static constexpr int kCols = 1 + 1 + 1 + 1 + 1 + 7 * 8 + 6 + 7 + 3 + 4 + 3 + 3 + 3 + 4 + 3 + 3 + 6 + 6 + 6 + 6 + 7 + 7 + 7 +
                               7 + 6 + 7 + 1 + 1 + 7 + 7 + 7 + 7 + 1;
  explicit Telemetry(size_t max_ticks) : rows(max_ticks), buf(max_ticks * kCols, 0.0) {}
  size_t rows;
  std::vector<double> buf;
  std::atomic<size_t> n{0};  // rows written so far; row i is at buf[(i % rows) * kCols]
  double* next() { return buf.data() + (n.load(std::memory_order_relaxed) % rows) * kCols; }
  void commit() { n.fetch_add(1, std::memory_order_release); }
  bool save(const std::string& path) const;  // the ring, oldest first, float64
  // the rows of servo ticks first … last still in the ring, float32 (*complete: all of them were)
  bool saveTicks(const std::string& path, uint64_t first, uint64_t last, bool* complete, size_t* written) const;
};

/// A request for an episode's telemetry (ControlOp::SaveLog): ticks first … last to <log dir>/telemetry_<id>.bin.
struct LogRequest {
  uint64_t first = 0, last = 0, id = 0;
};

struct TickOut {
  Vec7 tau;
  bool finish = false;
};

class Core {
 public:
  explicit Core(const Config& c);

  void begin(const TickIn& in);  // the control loop starts: Hold at the measured pose, the torque from 0
  TickOut tick(const TickIn& in);

  // comm thread → core
  bool pushCommand(const CommandPacket& p) { return commands_.push(p); }
  bool pushControl(const ControlPacket& p) { return controls_.push(p); }
  bool pushJoint(const JointCommandPacket& p) { return joints_.push(p); }
  // core → the log writer thread
  bool popLogRequest(LogRequest* r) { return log_requests_.pop(r); }
  void reject() { rejected_.fetch_add(1, std::memory_order_relaxed); }
  // backend → core
  void robotError() { robot_error_.store(true, std::memory_order_relaxed); }
  // diagnostics: record every tick; float = only Coriolis (the robot gravity-compensates itself), no controller
  Telemetry* telemetry = nullptr;
  std::string franka_log_path;  // where libfranka's own last records go after a control exception
  bool float_mode = false;
  // core → comm thread / gripper thread
  SeqLock<StatePacket> state;
  std::atomic<double> grip_target{1.0};
  std::atomic<double> gripper_width{0.0};
  std::atomic<bool> gripper_busy{false}, gripper_ok{true}, shutdown{false};
  Mode mode() const { return mode_; }
  const Config& config() const { return c_; }

 private:
  void control(const ControlPacket& p, const TickIn& in);
  void enterHold(const TickIn& in);
  void enterStopping(FaultCode f);
  void applyDecision(const CommandPacket& cmd, const TickIn& in);
  void applyBrake(const TickIn& in, bool count);
  void publish(const TickIn& in);
  Vec6 brake(const TickIn& in) const;
  Vec7 jointMove(const TickIn& in);
  // joint episode (protocol.hpp)
  void applyJoint(const JointCommandPacket& p, const TickIn& in);
  void jointBrake();
  Vec7 jointTick(const TickIn& in);
  Vec7 jointLaw(const TickIn& in, const Vec7& qr, const Vec7& dqr, const Vec7& ddqr) const;

  Config c_;
  Osc osc_;
  Mode mode_ = Mode::Idle;
  FaultCode fault_ = FaultCode::None;
  SpscQueue<CommandPacket, 16> commands_;
  SpscQueue<ControlPacket, 16> controls_;
  SpscQueue<JointCommandPacket, 16> joints_;
  SpscQueue<LogRequest, 8> log_requests_;
  std::atomic<uint32_t> rejected_{0};
  std::atomic<bool> robot_error_{false};
  int D_, budget_;
  uint64_t tick_ = 0, seq_ = 0, period_ = 0;
  int in_dec_ = 0;  // ticks since the current period's snapshot
  bool awaiting_ = false, episode_reset_ = false, stop_anchor_ = false;
  RefState ref_snap_;
  bool persist_snap_ = false;
  Vec7 episode_posture_;
  int consecutive_misses_ = 0, rest_count_ = 0;
  uint32_t misses_ = 0, stale_ = 0, sat_ticks_ = 0, rate_ticks_ = 0, last_latency_ = 0;
  double jv_max_ = 0;
  // joint episode: the reference, the decision running (its kind, input, path knots from its application)
  Vec7 jq_ = Vec7::Zero(), jdq_ = Vec7::Zero(), ju_ = Vec7::Zero();
  Vec7 jddq_ = Vec7::Zero();      // the reference's acceleration in the last tick (telemetry)
  Vec7 jc_ = Vec7::Zero(), jcv_ = Vec7::Zero();  // the contact back-off's offset on the reference and its rate
  Vec7 jstage_u_ = Vec7::Zero();  // a staged Accel decision (flags bit 1): applied at the next period's start
  bool jstaged_ = false;
  JointKind jkind_ = JointKind::Brake;
  int jn_ = 0;                  // path knots (the reference at application + the points)
  double jt_ = 0;               // s since the path's application
  double jtk_[kJointPathMax + 1];
  Vec7 jpk_[kJointPathMax + 1], jvk_[kJointPathMax + 1];
  // joint move
  Vec7 move_q0_, move_q1_;
  double move_T_ = 0, move_t_ = 0, settle_t_ = 0;
};

}  // namespace sm

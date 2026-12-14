// The real FR3 through libfranka 0.20.4 (ROS Humble). Torque control at 1 kHz; gravity is the robot's own.
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/gripper_state.h>
#include <franka/logging/robot_state_log.hpp>
#include <franka/model.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

#include <cstdio>
#include <sstream>

#include "sm/backend.hpp"

namespace sm {
namespace {

TickIn makeInput(const franka::RobotState& s, const franka::Model& model, double t) {
  TickIn in;
  in.t = t;
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r) in.O_T_EE(r, c) = s.O_T_EE[4 * c + r];  // column-major
  in.m.q = Eigen::Map<const Vec7>(s.q.data());
  in.m.dq = Eigen::Map<const Vec7>(s.dq.data());
  const std::array<double, 42> J = model.zeroJacobian(franka::Frame::kEndEffector, s);
  const std::array<double, 49> M = model.mass(s);
  const std::array<double, 7> C = model.coriolis(s);
  in.m.J = Eigen::Map<const Mat67>(J.data());
  in.m.M = Eigen::Map<const Mat7>(M.data());
  in.m.coriolis = Eigen::Map<const Vec7>(C.data());
  in.m.pos = in.O_T_EE.block<3, 1>(0, 3);
  in.m.quat = quatFromMatrix(in.O_T_EE.block<3, 3>(0, 0));
  const Vec6 tw = in.m.J * in.m.dq;  // the TCP twist (the simulator: PhysX body velocity + the offset's lever arm)
  in.m.v = tw.head<3>();
  in.m.w = tw.tail<3>();
  in.f_ext = Eigen::Map<const Vec6>(s.O_F_ext_hat_K.data());
  in.tau_J = Eigen::Map<const Vec7>(s.tau_J.data());
  in.q_d = Eigen::Map<const Vec7>(s.q_d.data());
  in.dq_d = Eigen::Map<const Vec7>(s.dq_d.data());
  in.tau_J_d = Eigen::Map<const Vec7>(s.tau_J_d.data());
  in.dtau_J = Eigen::Map<const Vec7>(s.dtau_J.data());
  in.tau_ext = Eigen::Map<const Vec7>(s.tau_ext_hat_filtered.data());
  in.robot_mode = static_cast<double>(s.robot_mode);
  in.success_rate = s.control_command_success_rate;
  return in;
}

/// The robot's TCP (O_T_EE: Desk's end-effector configuration) against HERMES's FK at the same joints.
bool tcpMatches(const Config& c, const franka::RobotState& s, double* dp, double* dr) {
  Mat4 T;
  c.kin.tcp(Eigen::Map<const Vec7>(s.q.data()), &T, nullptr);
  Mat4 R;
  for (int cc = 0; cc < 4; ++cc)
    for (int r = 0; r < 4; ++r) R(r, cc) = s.O_T_EE[4 * cc + r];
  *dp = (T.block<3, 1>(0, 3) - R.block<3, 1>(0, 3)).norm();
  *dr = quatBoxMinus(quatFromMatrix(T.block<3, 3>(0, 0)), quatFromMatrix(R.block<3, 3>(0, 0))).norm();
  return *dp <= c.fk_tol_m && *dr <= c.fk_tol_rad;
}

std::string mode(franka::RobotMode m) {
  std::ostringstream ss;
  ss << m;
  return ss.str();
}

/// libfranka's own record of the last robot states and commands before a control exception (ControlException::log):
/// one CSV row per record.
void saveFrankaLog(const std::vector<franka::Record>& log, const std::string& path) {
  if (path.empty() || log.empty()) return;
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "time_ms,success_rate,mode");
  const char* names[] = {"q", "dq", "q_d", "tau_J", "tau_J_d", "dtau_J", "tau_ext", "cmd_tau"};
  for (const char* n : names)
    for (int i = 0; i < 7; ++i) std::fprintf(f, ",%s%d", n, i + 1);
  for (int i = 0; i < 6; ++i) std::fprintf(f, ",f_ext%d", i + 1);
  std::fprintf(f, "\n");
  for (const auto& r : log) {
    const auto& s = r.state;
    std::fprintf(f, "%llu,%.4f,%d", static_cast<unsigned long long>(s.time.toMSec()), s.control_command_success_rate,
                 static_cast<int>(s.robot_mode));
    for (const auto* a : {&s.q, &s.dq, &s.q_d, &s.tau_J, &s.tau_J_d, &s.dtau_J, &s.tau_ext_hat_filtered,
                          &r.command.torques.tau_J})
      for (int i = 0; i < 7; ++i) std::fprintf(f, ",%.6g", (*a)[i]);
    for (int i = 0; i < 6; ++i) std::fprintf(f, ",%.6g", s.O_F_ext_hat_K[i]);
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  std::fprintf(stderr, "[server] libfranka's last %zu records -> %s\n", log.size(), path.c_str());
}

class RealGripper : public GripperBackend {
 public:
  explicit RealGripper(const std::string& ip) : g_(ip) {}
  bool homing() override { return g_.homing(); }
  bool move(double w, double v) override { return g_.move(w, v); }
  bool grasp(double w, double v, double f, double ei, double eo) override { return g_.grasp(w, v, f, ei, eo); }
  bool read(double* width, double* max_width) override {
    const franka::GripperState s = g_.readOnce();
    *width = s.width;
    *max_width = s.max_width;
    return true;
  }

 private:
  franka::Gripper g_;
};

}  // namespace

int runReal(Core& core, const Config& c, const std::string& ip, GripperWorker** gripper_out) {
  std::fprintf(stderr, "[server] REAL ROBOT %s: connecting\n", ip.c_str());
  franka::Robot robot(ip, c.ignore_rt_kernel ? franka::RealtimeConfig::kIgnore : franka::RealtimeConfig::kEnforce);
  robot.setCollisionBehavior(c.lower_torque, c.upper_torque, c.lower_force, c.upper_force);
  robot.setLoad(c.load_mass, c.load_com, c.load_inertia);  // the wrist camera + mount (fr3.yaml extra_load)
  std::fprintf(stderr, "[server] extra load set: %.3f kg at (%.4f, %.4f, %.4f) m in the flange frame\n", c.load_mass,
               c.load_com[0], c.load_com[1], c.load_com[2]);
  franka::Model model = robot.loadModel();
  const franka::RobotState s0 = robot.readOnce();
  double dp, dr;
  if (!tcpMatches(c, s0, &dp, &dr)) {
    std::fprintf(stderr,
                 "[server] REFUSED: the robot's O_T_EE differs from HERMES's TCP by %.4f m / %.4f rad (tolerance "
                 "%.4f / %.4f). Set Desk's end effector to the Franka Hand preset (F_T_EE z = 0.1034, −45° yaw).\n",
                 dp, dr, c.fk_tol_m, c.fk_tol_rad);
    return 3;
  }
  std::fprintf(stderr, "[server] TCP check ok (%.2e m, %.2e rad); robot mode %s\n", dp, dr,
               mode(s0.robot_mode).c_str());
  static std::unique_ptr<GripperWorker> gripper;
  try {
    gripper = std::make_unique<GripperWorker>(core, c, std::make_unique<RealGripper>(ip));
    gripper->start();
    if (gripper_out) *gripper_out = gripper.get();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[server] gripper unavailable: %s (continuing without it)\n", e.what());
  }
  setupRealtimeThread(c);
  bool first = true;
  uint64_t ticks = 0, long_periods = 0;
  auto cb = [&](const franka::RobotState& s, franka::Duration period) -> franka::Torques {
    if (period.toMSec() > 1) ++long_periods;  // lost packets: the reference advances one tick per callback
    TickIn in = makeInput(s, model, ticks * c.osc.h);
    in.period = period.toSec();
    if (first) {
      core.begin(in);
      first = false;
    }
    ++ticks;
    const TickOut out = core.tick(in);
    std::array<double, 7> tau;
    for (int i = 0; i < 7; ++i) tau[i] = out.tau[i];
    franka::Torques cmd(tau);
    if (out.finish || (core.shutdown.load(std::memory_order_relaxed) && core.mode() == Mode::Hold))
      return franka::MotionFinished(cmd);
    return cmd;
  };
  int rc = 0;
  try {
    robot.control(cb, c.libfranka_rate_limiter, c.libfranka_cutoff_hz);
  } catch (const franka::ControlException& e) {
    core.robotError();
    std::fprintf(stderr, "[server] libfranka: %s\n", e.what());
    saveFrankaLog(e.log, core.franka_log_path);
    rc = 4;
  } catch (const franka::Exception& e) {
    core.robotError();
    std::fprintf(stderr, "[server] libfranka: %s\n", e.what());
    rc = 4;
  }
  std::fprintf(stderr, "[server] control ended after %llu ticks (%llu callbacks with a period > 1 ms)\n",
               static_cast<unsigned long long>(ticks), static_cast<unsigned long long>(long_periods));
  return rc;
}

int checkConnection(const Config& c, const std::string& ip) {
  std::printf("sm_franka_server --check-connection (read-only: no control loop, nothing set on the robot)\n");
  try {
    franka::Robot robot(ip, franka::RealtimeConfig::kIgnore);
    const franka::RobotState s = robot.readOnce();
    double dp, dr;
    const bool ok = tcpMatches(c, s, &dp, &dr);
    std::printf("robot %s, server version %u, mode %s\n", ip.c_str(), static_cast<unsigned>(robot.serverVersion()),
                mode(s.robot_mode).c_str());
    std::printf("q        [%.4f %.4f %.4f %.4f %.4f %.4f %.4f]\n", s.q[0], s.q[1], s.q[2], s.q[3], s.q[4], s.q[5],
                s.q[6]);
    std::printf("O_T_EE p [%.4f %.4f %.4f], F_T_EE z %.4f, m_ee %.3f kg, m_load %.3f kg\n", s.O_T_EE[12],
                s.O_T_EE[13], s.O_T_EE[14], s.F_T_EE[14], s.m_ee, s.m_load);
    std::printf("TCP vs HERMES FK: %.2e m, %.2e rad -> %s\n", dp, dr, ok ? "ok" : "MISMATCH (Desk end effector)");
    std::printf("joint-velocity ratio now %.3f\n", velocityRatio(c, Eigen::Map<const Vec7>(s.q.data()),
                                                                 Eigen::Map<const Vec7>(s.dq.data())));
    std::printf("current errors: %s\n", static_cast<std::string>(s.current_errors).c_str());
    return ok ? 0 : 3;
  } catch (const franka::Exception& e) {
    std::printf("libfranka: %s\n", e.what());
    return 4;
  }
}

}  // namespace sm

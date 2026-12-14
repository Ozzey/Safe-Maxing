// The server's configuration: fr3_hacs.yaml (HACS) or fr3.yaml (the tests); every value sourced there. A missing or malformed key is an error.
#pragma once

#include <array>
#include <string>

#include "sm/kinematics.hpp"
#include "sm/osc.hpp"

namespace sm {

struct Config {
  std::string robot_ip;
  int rt_priority = 80;
  bool ignore_rt_kernel = true, lock_memory = true;
  int cpu = -1;
  Kinematics kin;
  double fk_tol_m = 5e-4, fk_tol_rad = 5e-3;
  std::array<std::array<double, 2>, 7> q_lim;
  Vec7 qd_rect, qd_off, qd_dec;
  double torque_rate_limit = 1000;
  double velocity_guard_ratio = 0.95, position_guard_margin = 0.05;
  double hand_max_width = 0.08, hand_open_width = 0.08, hand_speed = 0.05, hand_force = 30, hand_eps_outer = 0.08;
  double hand_stroke_s = 0.8;
  int hand_poll_hz = 50;
  OscParams osc;
  bool libfranka_rate_limiter = false;
  double libfranka_cutoff_hz = 1000;
  double budget_s = 0.004;
  Vec6 brake_bound;
  int max_consecutive_misses = 5;
  double rest_speed = 0.01, rest_angular_speed = 0.05;
  int rest_decisions = 10;
  Vec7 goto_kp, goto_kd, goto_dmax;
  double goto_peak_velocity = 0.3, goto_min_duration = 2.0, goto_settle_s = 0.5, goto_tolerance = 0.01;
  // joint episode (protocol.hpp): the reference's braking acceleration (rad/s²), the largest joint tracking error
  // before a protective stop (rad), the largest path / acceleration decision accepted (rad/s²)
  double joint_brake_acc = 3.0, joint_track_max = 0.2, joint_accel_max = 5.0;
  // joint episode contact back-off (the demonstrations' teleoperation contact limit, on the joint reference): above
  // contact_force_limit N of external force the reference's TCP may not move further into the push and backs off at
  // contact_backoff m/s per N above it; the offset that leaves relaxes over contact_relax_s once the force is below
  double joint_contact_force_limit = 15.0, joint_contact_backoff = 0.002, joint_contact_relax_s = 1.0;
  double load_mass = 0.0;
  std::array<double, 3> load_com{0.0, 0.0, 0.0};
  std::array<double, 9> load_inertia{};
  std::array<double, 7> lower_torque, upper_torque;
  std::array<double, 6> lower_force, upper_force;
  std::string host = "127.0.0.1";
  int state_port = 47011, command_port = 47012, perception_port = 0;

  int decisionTicks() const { return static_cast<int>(osc.T / osc.h + 0.5); }
  int budgetTicks() const { return static_cast<int>(budget_s / osc.h + 0.5); }
};

Config loadConfig(const std::string& path);

/// The joint-velocity limits at q toward q_min (down) and toward q_max (up): per joint the smaller of the rectangular
/// bound and the position-based limit max(0, −q̇_off + √(2 q̈_dec · distance)) (SPEC).
void velocityLimits(const Config& c, const Vec7& q, Vec7* down, Vec7* up);
/// max_j |q̇_j| / limit_j in the direction of motion (inf where a moving joint's limit is 0).
double velocityRatio(const Config& c, const Vec7& q, const Vec7& dq);

}  // namespace sm

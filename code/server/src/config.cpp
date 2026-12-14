#include "sm/config.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace sm {
namespace {

YAML::Node req(const YAML::Node& n, const std::string& key, const std::string& where) {
  if (!n[key]) throw std::runtime_error("fr3.yaml: missing " + where + "." + key);
  return n[key];
}

template <int N>
Eigen::Matrix<double, N, 1> vecN(const YAML::Node& n, const std::string& key, const std::string& where) {
  const YAML::Node v = req(n, key, where);
  if (!v.IsSequence() || static_cast<int>(v.size()) != N)
    throw std::runtime_error("fr3.yaml: " + where + "." + key + " must have " + std::to_string(N) + " entries");
  Eigen::Matrix<double, N, 1> out;
  for (int i = 0; i < N; ++i) out[i] = v[i].as<double>();
  return out;
}

template <size_t N>
std::array<double, N> arrN(const YAML::Node& n, const std::string& key, const std::string& where) {
  const auto v = vecN<static_cast<int>(N)>(n, key, where);
  std::array<double, N> out;
  for (size_t i = 0; i < N; ++i) out[i] = v[static_cast<int>(i)];
  return out;
}

}  // namespace

Config loadConfig(const std::string& path) {
  const YAML::Node y = YAML::LoadFile(path);
  Config c;
  const auto robot = req(y, "robot", ""), rt = req(robot, "realtime", "robot");
  c.robot_ip = req(robot, "ip", "robot").as<std::string>();
  c.rt_priority = req(rt, "priority", "robot.realtime").as<int>();
  c.ignore_rt_kernel = req(rt, "ignore_rt_kernel", "robot.realtime").as<bool>();
  c.lock_memory = req(rt, "lock_memory", "robot.realtime").as<bool>();
  c.cpu = req(rt, "cpu", "robot.realtime").as<int>();

  const auto k = req(y, "kinematics", "");
  const auto dh = req(k, "dh_a_d_alpha", "kinematics");
  if (!dh.IsSequence() || dh.size() != 7) throw std::runtime_error("fr3.yaml: kinematics.dh_a_d_alpha needs 7 rows");
  for (int j = 0; j < 7; ++j)
    for (int i = 0; i < 3; ++i) c.kin.dh[j][i] = dh[j][i].as<double>();
  c.kin.flange_d = req(k, "flange_d", "kinematics").as<double>();
  c.kin.hand_yaw = req(k, "hand_yaw", "kinematics").as<double>();
  c.kin.tcp_offset = req(k, "tcp_offset", "kinematics").as<double>();
  c.fk_tol_m = req(k, "fk_check_tol_m", "kinematics").as<double>();
  c.fk_tol_rad = req(k, "fk_check_tol_rad", "kinematics").as<double>();

  const auto j = req(y, "joints", "");
  const auto lim = req(j, "position_limits", "joints");
  for (int i = 0; i < 7; ++i) c.q_lim[i] = {lim[i][0].as<double>(), lim[i][1].as<double>()};
  c.qd_rect = vecN<7>(j, "velocity_limits", "joints");
  c.qd_off = vecN<7>(j, "velocity_offset", "joints");
  c.qd_dec = vecN<7>(j, "velocity_deceleration", "joints");
  c.osc.tau_max = vecN<7>(j, "torque_limits", "joints");
  c.torque_rate_limit = req(j, "torque_rate_limit", "joints").as<double>();
  c.velocity_guard_ratio = req(j, "velocity_guard_ratio", "joints").as<double>();
  c.position_guard_margin = req(j, "position_guard_margin", "joints").as<double>();

  const auto h = req(y, "hand", "");
  c.hand_max_width = req(h, "max_width", "hand").as<double>();
  c.hand_open_width = req(h, "open_width", "hand").as<double>();
  c.hand_speed = req(h, "speed", "hand").as<double>();
  c.hand_force = req(h, "grasp_force", "hand").as<double>();
  c.hand_eps_outer = req(h, "grasp_epsilon_outer", "hand").as<double>();
  c.hand_stroke_s = req(h, "stroke_s", "hand").as<double>();
  c.hand_poll_hz = req(h, "poll_hz", "hand").as<int>();

  const auto o = req(y, "controller", "");
  c.osc.h = req(o, "servo_dt", "controller").as<double>();
  c.osc.T = req(o, "decision_dt", "controller").as<double>();
  c.osc.kp = vecN<6>(o, "stiffness", "controller");
  const Vec6 zeta = vecN<6>(o, "damping_ratio", "controller");
  c.osc.kd = 2.0 * c.osc.kp.cwiseSqrt().cwiseProduct(zeta);
  c.osc.kn = req(o, "nullspace_stiffness", "controller").as<double>();
  c.osc.dn = req(o, "nullspace_damping", "controller").as<double>();
  c.osc.caps = {req(o, "f_cap", "controller").as<double>(), req(o, "m_cap", "controller").as<double>(),
                req(o, "f_bound", "controller").as<double>(), req(o, "m_bound", "controller").as<double>()};
  c.osc.input_limit = vecN<6>(o, "input_limit", "controller");
  c.osc.ramp = req(o, "ramp_s", "controller").as<double>();
  c.osc.restart_carry = req(o, "restart_carry", "controller").as<bool>();
  c.osc.coriolis = req(o, "coriolis_compensation", "controller").as<bool>();
  c.osc.latency_compensation = req(o, "latency_compensation", "controller").as<bool>();
  c.osc.torque_rate = req(o, "torque_rate_command", "controller").as<double>();
  if (o["friction_compensation"]) {
    const auto fc = o["friction_compensation"];
    c.osc.friction = vecN<7>(fc, "coulomb", "controller.friction_compensation");
    c.osc.friction_eps = req(fc, "eps", "controller.friction_compensation").as<double>();
    c.osc.friction_lead = req(fc, "lead", "controller.friction_compensation").as<double>();
  }
  if (o["velocity_assist"]) c.osc.vel_assist = vecN<7>(o, "velocity_assist", "controller");
  if (o["velocity_assist_kp"]) c.osc.assist_kp = o["velocity_assist_kp"].as<double>();
  if (o["tracking"]) {
    const std::string tr = o["tracking"].as<std::string>();
    if (tr != "joint" && tr != "task") throw std::runtime_error("fr3.yaml: controller.tracking is joint or task");
    c.osc.joint_tracking = tr == "joint";
  }
  if (o["joint_tracking"]) {
    const auto jt = o["joint_tracking"];
    c.osc.ik_gain = req(jt, "ik_gain", "controller.joint_tracking").as<double>();
    c.osc.ik_damping = req(jt, "ik_damping", "controller.joint_tracking").as<double>();
    c.osc.ik_null = req(jt, "null_gain", "controller.joint_tracking").as<double>();
    c.osc.ddq_max = req(jt, "ddq_max", "controller.joint_tracking").as<double>();
    c.osc.null_vmax = req(jt, "null_vmax", "controller.joint_tracking").as<double>();
    c.osc.dq_max = 0.8 * c.qd_rect;
  }
  c.libfranka_rate_limiter = req(o, "libfranka_rate_limiter", "controller").as<bool>();
  c.libfranka_cutoff_hz = req(o, "libfranka_cutoff_hz", "controller").as<double>();
  if (c.osc.torque_rate > c.torque_rate_limit)
    throw std::runtime_error("fr3.yaml: controller.torque_rate_command above joints.torque_rate_limit");

  const auto d = req(y, "decision", "");
  c.budget_s = req(d, "budget_s", "decision").as<double>();
  c.brake_bound = vecN<6>(d, "brake_bound", "decision");
  c.max_consecutive_misses = req(d, "max_consecutive_misses", "decision").as<int>();
  if (c.budget_s <= 0 || c.budget_s >= c.osc.T) throw std::runtime_error("fr3.yaml: decision.budget_s not in (0, Δ)");

  const auto s = req(y, "stop", "");
  c.rest_speed = req(s, "rest_speed", "stop").as<double>();
  c.rest_angular_speed = req(s, "rest_angular_speed", "stop").as<double>();
  c.rest_decisions = req(s, "rest_decisions", "stop").as<int>();

  const auto g = req(y, "goto", "");
  c.goto_kp = vecN<7>(g, "stiffness", "goto");
  c.goto_kd = vecN<7>(g, "damping", "goto");
  c.goto_dmax = vecN<7>(g, "damping_max", "goto");
  c.osc.jkp = c.goto_kp;  // joint tracking: the goto move's gains (Franka's FR3 values, smooth on the robot)
  c.osc.jzeta = c.goto_kd;
  c.osc.jdmax = c.goto_dmax;
  c.osc.kin = c.kin;
  c.goto_peak_velocity = req(g, "peak_velocity", "goto").as<double>();
  c.goto_min_duration = req(g, "min_duration", "goto").as<double>();
  c.goto_settle_s = req(g, "settle_s", "goto").as<double>();
  c.goto_tolerance = req(g, "tolerance", "goto").as<double>();
  if (const auto jt = y["joint"]) {  // the joint episode (optional: the defaults of config.hpp)
    if (jt["brake_acc"]) c.joint_brake_acc = jt["brake_acc"].as<double>();
    if (jt["track_max"]) c.joint_track_max = jt["track_max"].as<double>();
    if (jt["accel_max"]) c.joint_accel_max = jt["accel_max"].as<double>();
    if (jt["contact_force_limit"]) c.joint_contact_force_limit = jt["contact_force_limit"].as<double>();
    if (jt["contact_backoff"]) c.joint_contact_backoff = jt["contact_backoff"].as<double>();
    if (jt["contact_relax_s"]) c.joint_contact_relax_s = jt["contact_relax_s"].as<double>();
    if (c.joint_brake_acc <= 0 || c.joint_track_max <= 0 || c.joint_accel_max <= 0)
      throw std::runtime_error("fr3.yaml: joint.brake_acc, track_max and accel_max must be > 0");
    if (c.joint_contact_force_limit < 0 || c.joint_contact_backoff < 0 || c.joint_contact_relax_s <= 0)
      throw std::runtime_error("fr3.yaml: joint.contact_force_limit, contact_backoff >= 0, contact_relax_s > 0");
  }

  if (y["extra_load"]) {
    const auto l = y["extra_load"];
    c.load_mass = req(l, "mass", "extra_load").as<double>();
    c.load_com = arrN<3>(l, "com", "extra_load");
    c.load_inertia = arrN<9>(l, "inertia", "extra_load");
    if (c.load_mass < 0.0 || c.load_mass > 1.5) throw std::runtime_error("fr3.yaml: extra_load.mass not in [0, 1.5] kg");
  }
  const auto cb = req(y, "collision_behavior", "");
  c.lower_torque = arrN<7>(cb, "lower_torque", "collision_behavior");
  c.upper_torque = arrN<7>(cb, "upper_torque", "collision_behavior");
  c.lower_force = arrN<6>(cb, "lower_force", "collision_behavior");
  c.upper_force = arrN<6>(cb, "upper_force", "collision_behavior");

  const auto n = req(y, "network", "");
  c.host = req(n, "host", "network").as<std::string>();
  c.state_port = req(n, "state_port", "network").as<int>();
  c.command_port = req(n, "command_port", "network").as<int>();
  c.perception_port = n["perception_port"] ? n["perception_port"].as<int>() : 0;
  return c;
}

void velocityLimits(const Config& c, const Vec7& q, Vec7* down, Vec7* up) {
  for (int i = 0; i < 7; ++i) {
    const double lo = c.q_lim[i][0], hi = c.q_lim[i][1];
    const double u = -c.qd_off[i] + std::sqrt(std::max(0.0, 2.0 * c.qd_dec[i] * (hi - q[i])));
    const double dn = -c.qd_off[i] + std::sqrt(std::max(0.0, 2.0 * c.qd_dec[i] * (q[i] - lo)));
    (*up)[i] = std::min(c.qd_rect[i], std::max(0.0, u));
    (*down)[i] = std::min(c.qd_rect[i], std::max(0.0, dn));
  }
}

double velocityRatio(const Config& c, const Vec7& q, const Vec7& dq) {
  Vec7 down, up;
  velocityLimits(c, q, &down, &up);
  double r = 0.0;
  for (int i = 0; i < 7; ++i) {
    const double lim = dq[i] >= 0 ? up[i] : down[i];
    const double s = std::abs(dq[i]);
    r = std::max(r, lim > 0 ? s / lim : (s > 0 ? std::numeric_limits<double>::infinity() : 0.0));
  }
  return r;
}

}  // namespace sm

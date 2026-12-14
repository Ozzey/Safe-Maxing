#include "sm/core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sm {

bool Telemetry::save(const std::string& path) const {
  const size_t total = n.load(std::memory_order_acquire), kept = std::min(total, rows);
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  for (size_t i = total - kept; i < total; ++i) std::fwrite(buf.data() + (i % rows) * kCols, sizeof(double), kCols, f);
  std::fclose(f);
  FILE* h = std::fopen((path + ".json").c_str(), "w");
  if (!h) return false;
  std::fprintf(h, "{\"rows\": %zu, \"cols\": %d, \"dtype\": \"<f8\", \"ticks_recorded\": %zu, \"fields\": \"%s\"}\n", kept,
               kCols, total, kFields);
  std::fclose(h);
  return true;
}

bool Telemetry::saveTicks(const std::string& path, uint64_t first, uint64_t last, bool* complete, size_t* written) const {
  const size_t total = n.load(std::memory_order_acquire), kept = std::min(total, rows);
  const size_t lo0 = total - kept;
  auto tick_of = [&](size_t i) { return static_cast<uint64_t>(buf[(i % rows) * kCols + kCols - 1]); };
  size_t lo = lo0, hi = total;  // the first row with tick >= first (rows are in tick order)
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (tick_of(mid) < first) lo = mid + 1; else hi = mid;
  }
  const size_t begin = lo;
  hi = total;  // the first row with tick > last
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (tick_of(mid) <= last) lo = mid + 1; else hi = mid;
  }
  const size_t end = lo;
  *complete = kept > 0 && (begin > lo0 || tick_of(lo0) <= first);
  *written = end - begin;
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  std::vector<float> row(kCols);
  for (size_t i = begin; i < end; ++i) {
    const double* r = buf.data() + (i % rows) * kCols;
    for (int k = 0; k < kCols; ++k) row[k] = static_cast<float>(r[k]);
    std::fwrite(row.data(), sizeof(float), kCols, f);
  }
  std::fclose(f);
  FILE* h = std::fopen((path + ".json").c_str(), "w");
  if (!h) return false;
  std::fprintf(h, "{\"rows\": %zu, \"cols\": %d, \"dtype\": \"<f4\", \"first_tick\": %llu, \"last_tick\": %llu, "
               "\"complete\": %s, \"fields\": \"%s\"}\n", *written, kCols, (unsigned long long)first,
               (unsigned long long)last, *complete ? "true" : "false", kFields);
  std::fclose(h);
  return true;
}

Core::Core(const Config& c) : c_(c), osc_(c.osc), D_(c.decisionTicks()), budget_(c.budgetTicks()) {
  episode_posture_.setZero();
  move_q0_.setZero();
  move_q1_.setZero();
}

void Core::begin(const TickIn& in) {
  osc_.reset(Vec7::Zero());
  tick_ = 0;
  in_dec_ = 0;
  fault_ = FaultCode::None;
  enterHold(in);
}

void Core::enterHold(const TickIn& in) {
  osc_.setReference({in.m.pos, Vec3::Zero(), Vec3::Zero(), in.m.quat});
  osc_.anchorJoints();
  osc_.setPersist(true);
  osc_.setPosture(in.m.q);
  osc_.startDecision(Vec6::Zero(), in.m, 0.0);
  mode_ = Mode::Hold;
  awaiting_ = false;
}

void Core::enterStopping(FaultCode f) {
  if (f != FaultCode::None && fault_ == FaultCode::None) fault_ = f;
  if (mode_ == Mode::Fault || mode_ == Mode::Stopping) return;
  mode_ = Mode::Stopping;
  awaiting_ = false;
  rest_count_ = 0;
  stop_anchor_ = true;  // the next tick holds the pose it measures (impedance; no re-armed deadbeat brake)
}

Vec6 Core::brake(const TickIn& in) const {
  Vec6 tw;
  tw << in.m.v, in.m.w;
  return (-tw / c_.osc.T).cwiseMin(c_.brake_bound).cwiseMax(-c_.brake_bound);  // runtime.fallback_brake
}

void Core::applyBrake(const TickIn& in, bool count) {
  osc_.setReference(ref_snap_);  // a persistent reference continues from its snapshot value
  osc_.startDecision(brake(in), in.m, in_dec_ * c_.osc.h);
  if (count) {
    ++misses_;
    if (++consecutive_misses_ >= c_.max_consecutive_misses) enterStopping(FaultCode::Deadline);
  }
}

void Core::applyDecision(const CommandPacket& cmd, const TickIn& in) {
  if (episode_reset_) {  // the episode's first decision: the simulator's controller reset, then this decision
    osc_.reset(osc_.tauPrev());
    osc_.setPosture(episode_posture_);
    episode_reset_ = false;
  }
  grip_target.store(cmd.grip > 0 ? 1.0 : -1.0, std::memory_order_relaxed);
  if (cmd.flags & kRefSet) {
    osc_.setReference({Vec3(cmd.ref_pos), Vec3(cmd.ref_v), Vec3(cmd.ref_w),
                       Quat(cmd.ref_quat[0], cmd.ref_quat[1], cmd.ref_quat[2], cmd.ref_quat[3])});
  } else {
    osc_.setReference(ref_snap_);
  }
  osc_.setPersist(cmd.flags & kPersist);
  if (cmd.flags & kPostureSet) osc_.setPosture(Vec7(cmd.posture));
  Vec6 u;
  for (int i = 0; i < 6; ++i) u[i] = cmd.u[i];
  osc_.startDecision(u, in.m, in_dec_ * c_.osc.h);
  consecutive_misses_ = 0;
}

void Core::publish(const TickIn& in) {
  StatePacket s;
  std::memset(&s, 0, sizeof s);
  s.magic = kStateMagic;
  s.version = kProtocolVersion;
  s.mode = static_cast<uint16_t>(mode_);
  s.seq = (mode_ == Mode::Episode || mode_ == Mode::Joint) ? seq_ : period_;
  s.tick = tick_;
  s.t = in.t;
  for (int i = 0; i < 7; ++i) {
    s.q[i] = in.m.q[i];
    s.dq[i] = in.m.dq[i];
    s.tau_cmd[i] = osc_.tauPrev()[i];
  }
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r) s.O_T_EE[4 * c + r] = in.O_T_EE(r, c);
  const RefState r = osc_.refState();
  for (int i = 0; i < 3; ++i) {
    s.ref_pos[i] = r.pos[i];
    s.ref_v[i] = r.v[i];
    s.ref_w[i] = r.w[i];
  }
  for (int i = 0; i < 4; ++i) s.ref_quat[i] = r.quat[i];
  const bool fresh_episode = mode_ == Mode::Episode && episode_reset_;  // what the reset controller holds
  const Vec7& post = fresh_episode ? episode_posture_ : osc_.posture();
  for (int i = 0; i < 7; ++i) s.posture[i] = post[i];
  s.persist = fresh_episode ? 0 : (osc_.persist() ? 1 : 0);
  s.width = gripper_width.load(std::memory_order_relaxed);
  for (int i = 0; i < 6; ++i) s.f_ext[i] = in.f_ext[i];
  s.jv_ratio_max = jv_max_;
  s.grip_target = grip_target.load(std::memory_order_relaxed);
  s.gripper_busy = gripper_busy.load(std::memory_order_relaxed);
  s.gripper_ok = gripper_ok.load(std::memory_order_relaxed);
  s.fault = static_cast<uint8_t>(fault_);
  s.deadline_misses = misses_;
  s.stale_commands = stale_;
  s.rejected_commands = rejected_.load(std::memory_order_relaxed);
  s.torque_sat_ticks = sat_ticks_;
  s.rate_limited_ticks = rate_ticks_;
  s.last_latency_ticks = last_latency_;
  for (int i = 0; i < 7; ++i) {
    s.q_ref[i] = mode_ == Mode::Joint ? jq_[i] : in.m.q[i];
    s.dq_ref[i] = mode_ == Mode::Joint ? jdq_[i] : 0.0;
  }
  state.store(s);
  jv_max_ = 0;
}

void Core::control(const ControlPacket& p, const TickIn& in) {
  switch (static_cast<ControlOp>(p.op)) {
    case ControlOp::Ping:
      publish(in);
      break;
    case ControlOp::StartEpisode:
      if (mode_ != Mode::Hold || fault_ != FaultCode::None) break;
      for (int i = 0; i < 7; ++i) episode_posture_[i] = p.posture[i];
      mode_ = Mode::Episode;
      episode_reset_ = true;
      seq_ = 0;
      in_dec_ = 0;
      misses_ = stale_ = sat_ticks_ = rate_ticks_ = 0;
      consecutive_misses_ = 0;
      break;
    case ControlOp::Stop:
      if (mode_ == Mode::Episode || mode_ == Mode::Moving || mode_ == Mode::Joint) enterStopping(FaultCode::None);
      break;
    case ControlOp::StartJoint:
      if (mode_ != Mode::Hold || fault_ != FaultCode::None) break;
      jq_ = in.m.q;
      jdq_.setZero();
      ju_.setZero();
      jkind_ = JointKind::Brake;
      jstaged_ = false;
      jc_.setZero();
      jcv_.setZero();
      mode_ = Mode::Joint;
      episode_reset_ = false;
      awaiting_ = false;
      seq_ = 0;
      in_dec_ = 0;
      misses_ = stale_ = sat_ticks_ = rate_ticks_ = 0;
      consecutive_misses_ = 0;
      break;
    case ControlOp::Hold:
      if (mode_ == Mode::Hold) enterHold(in);
      break;
    case ControlOp::Goto: {
      if (mode_ != Mode::Hold || fault_ != FaultCode::None) break;
      Vec7 q1;
      bool ok = true;
      for (int i = 0; i < 7; ++i) {
        q1[i] = p.q_target[i];
        ok = ok && std::isfinite(q1[i]) && q1[i] > c_.q_lim[i][0] + c_.position_guard_margin + 0.05 &&
             q1[i] < c_.q_lim[i][1] - c_.position_guard_margin - 0.05;
      }
      if (!ok) {
        rejected_.fetch_add(1, std::memory_order_relaxed);
        break;
      }
      move_q0_ = in.m.q;
      move_q1_ = q1;
      const double dq = (q1 - move_q0_).cwiseAbs().maxCoeff();
      move_T_ = std::max({p.duration, c_.goto_min_duration, 1.875 * dq / c_.goto_peak_velocity});
      move_t_ = 0;
      settle_t_ = 0;
      mode_ = Mode::Moving;
      break;
    }
    case ControlOp::ClearFault:
      if (mode_ == Mode::Hold) fault_ = FaultCode::None;
      break;
    case ControlOp::Grip:
      if (mode_ == Mode::Hold) grip_target.store(p.posture[0] > 0 ? 1.0 : -1.0, std::memory_order_relaxed);
      break;
    case ControlOp::SaveLog:
      if (telemetry && p.posture[0] >= 0 && p.posture[1] >= p.posture[0] && p.posture[2] >= 0)
        log_requests_.push({static_cast<uint64_t>(p.posture[0]), static_cast<uint64_t>(p.posture[1]),
                            static_cast<uint64_t>(p.posture[2])});
      break;
    case ControlOp::Shutdown:
      shutdown.store(true, std::memory_order_relaxed);
      if (mode_ == Mode::Episode || mode_ == Mode::Moving || mode_ == Mode::Joint) enterStopping(FaultCode::None);
      break;
  }
}

Vec7 Core::jointMove(const TickIn& in) {
  move_t_ += c_.osc.h;
  const double x = std::min(1.0, move_t_ / move_T_);
  const double s = x * x * x * (10 - 15 * x + 6 * x * x);
  const double ds = x < 1.0 ? 30 * x * x * (1 - x) * (1 - x) / move_T_ : 0.0;
  const double dds = x < 1.0 ? 60 * x * (1 - x) * (1 - 2 * x) / (move_T_ * move_T_) : 0.0;
  const Vec7 qd = move_q0_ + (move_q1_ - move_q0_) * s;
  const Vec7 dqd = (move_q1_ - move_q0_) * ds;
  const Vec7 qddd = (move_q1_ - move_q0_) * dds;
  // joint stiffness K (N m/rad) with each joint critically damped for its own inertia, D = 2 ζ √(K M_jj) (the robot's
  // mass matrix, every tick), plus the trajectory's inertial feedforward M q̈_d
  const Vec7 D = (2.0 * c_.goto_kd.cwiseProduct((c_.goto_kp.cwiseProduct(in.m.M.diagonal().cwiseMax(1e-4))).cwiseSqrt()))
                     .cwiseMin(c_.goto_dmax);
  Vec7 tau = c_.goto_kp.cwiseProduct(qd - in.m.q) + D.cwiseProduct(dqd - in.m.dq) + in.m.M * qddd;
  if (c_.osc.coriolis) tau += in.m.coriolis;
  if (x >= 1.0 && (move_q1_ - in.m.q).cwiseAbs().maxCoeff() < c_.goto_tolerance) settle_t_ += c_.osc.h;
  return tau;
}

// ------------------------------------------------------------------------------------------------ joint episode
Vec7 Core::jointLaw(const TickIn& in, const Vec7& qr, const Vec7& dqr, const Vec7& ddqr) const {
  // the goto move's law on the reference: joint stiffness, each joint critically damped for its own inertia, the
  // reference's acceleration through the mass matrix (computed torque), Coriolis (gravity: the robot's own)
  const Vec7 D = (2.0 * c_.goto_kd.cwiseProduct((c_.goto_kp.cwiseProduct(in.m.M.diagonal().cwiseMax(1e-4))).cwiseSqrt()))
                     .cwiseMin(c_.goto_dmax);
  const Vec7 ff = ddqr.cwiseMin(c_.osc.ddq_max).cwiseMax(-c_.osc.ddq_max);
  Vec7 tau = c_.goto_kp.cwiseProduct(qr - in.m.q) + D.cwiseProduct(dqr - in.m.dq) + in.m.M * ff;
  if (c_.osc.coriolis) tau += in.m.coriolis;
  return tau;
}

void Core::jointBrake() {
  jkind_ = JointKind::Brake;
  jstaged_ = false;
}

void Core::applyJoint(const JointCommandPacket& p, const TickIn& in) {
  grip_target.store(p.grip > 0 ? 1.0 : -1.0, std::memory_order_relaxed);
  const auto kind = static_cast<JointKind>(p.kind);
  if (kind == JointKind::Accel && (p.flags & 2u)) {  // staged: from the next period's first tick (tick())
    for (int i = 0; i < 7; ++i) jstage_u_[i] = p.u[i];
    jstaged_ = true;
    return;
  }
  jstaged_ = false;
  if (kind == JointKind::Accel) {
    if (p.flags & 1u) {  // a free decision: from the state measured now
      jq_ = in.m.q;
      jdq_ = in.m.dq;
    }
    for (int i = 0; i < 7; ++i) ju_[i] = p.u[i];
    jkind_ = JointKind::Accel;
    return;
  }
  if (kind == JointKind::Brake) {
    jointBrake();
    return;
  }
  // a path: knots from the reference where it is applied (δ after its snapshot) through the points still ahead
  const double delta = in_dec_ * c_.osc.h;
  const bool anchored = p.flags & 1u;
  auto point = [&p](uint32_t k) {
    Vec7 v;
    for (int i = 0; i < 7; ++i) v[i] = p.points[7 * k + i];
    return v;
  };
  int m = 0;
  jtk_[0] = 0.0;
  jpk_[0] = jq_;
  jvk_[0] = jdq_;
  for (uint32_t k = anchored ? 1 : 0; k < p.n; ++k) {
    const double t = (anchored ? k : k + 1) * p.dt - delta;
    if (t <= jtk_[m] + 1e-3) continue;
    ++m;
    jtk_[m] = t;
    jpk_[m] = point(k);
    // anchored: the tangent from the path's own points (the same at every resend); the last knot at rest
    if (anchored) jvk_[m] = k + 1 < p.n ? Vec7((point(k + 1) - point(k - 1)) / (2.0 * p.dt)) : Vec7(Vec7::Zero());
  }
  if (m == 0) {
    jointBrake();
    return;
  }
  if (!anchored)
    for (int k = 1; k < m; ++k) jvk_[k] = (jpk_[k + 1] - jpk_[k - 1]) / (jtk_[k + 1] - jtk_[k - 1]);
  jvk_[m].setZero();  // at rest at the last point (held there if no decision follows)
  jn_ = m + 1;
  jt_ = 0.0;
  jkind_ = JointKind::Path;
}

Vec7 Core::jointTick(const TickIn& in) {
  const double h = c_.osc.h;
  Vec7 u = Vec7::Zero();
  if (jkind_ == JointKind::Path) {
    jt_ += h;
    if (jt_ >= jtk_[jn_ - 1]) {
      jq_ = jpk_[jn_ - 1];
      jdq_.setZero();
      jkind_ = JointKind::Brake;  // (at rest at the end: held)
    } else {
      int k = 0;
      while (k + 2 < jn_ && jt_ >= jtk_[k + 1]) ++k;
      const double T = jtk_[k + 1] - jtk_[k], x = (jt_ - jtk_[k]) / T;
      const double x2 = x * x, x3 = x2 * x;
      const Vec7 &p0 = jpk_[k], &p1 = jpk_[k + 1];
      const Vec7 m0 = jvk_[k] * T, m1 = jvk_[k + 1] * T;
      jq_ = (2 * x3 - 3 * x2 + 1) * p0 + (x3 - 2 * x2 + x) * m0 + (-2 * x3 + 3 * x2) * p1 + (x3 - x2) * m1;
      jdq_ = ((6 * x2 - 6 * x) * p0 + (3 * x2 - 4 * x + 1) * m0 + (-6 * x2 + 6 * x) * p1 + (3 * x2 - 2 * x) * m1) / T;
      u = ((12 * x - 6) * p0 + (6 * x - 4) * m0 + (-12 * x + 6) * p1 + (6 * x - 2) * m1) / (T * T);
    }
  } else {
    if (jkind_ == JointKind::Accel) {
      u = ju_;
    } else {  // brake: along the reference's direction, all joints to rest together
      const double speed = jdq_.cwiseAbs().maxCoeff();
      if (speed > 1e-12) u = -jdq_ / speed * std::min(c_.joint_brake_acc, speed / h);
    }
    Vec7 v = jdq_ + u * h;  // the reference's speed bound (the joints' velocity guard is the robot's backstop)
    v = v.cwiseMin(c_.osc.dq_max).cwiseMax(-c_.osc.dq_max);
    u = (v - jdq_) / h;
    jq_ += jdq_ * h + 0.5 * u * h * h;
    jdq_ = v;
  }
  // contact back-off (as the teleoperation the policies were demonstrated with limited contact: contact
  // settles near the limit instead of growing to a reflex, 2026-12-13: a held cube pressed onto the table reached the
  // 25 N cartesian reflex). O_F_ext_hat_K points the way the gripper pushes; above the limit the reference's TCP
  // velocity along it is capped at -backoff (F - limit), through an offset on the reference (the decisions' own
  // reference, q_ref in the state, is unchanged); below it the offset relaxes over contact_relax_s.
  jcv_.setZero();
  const Vec3 F = in.f_ext.head<3>();
  const double f = F.norm();
  if (c_.joint_contact_force_limit > 0 && f > c_.joint_contact_force_limit) {
    const Vec3 push = F / f;
    const Eigen::Matrix<double, 3, 7> Jl = in.m.J.topRows<3>();
    const double into = push.dot(Jl * jdq_);  // (the decisions' reference: the offset's rate makes up the rest)
    const double allowed = -c_.joint_contact_backoff * (f - c_.joint_contact_force_limit);
    if (into > allowed) {
      const Eigen::Matrix3d A = Jl * Jl.transpose() + 1e-6 * Eigen::Matrix3d::Identity();
      jcv_ = Jl.transpose() * A.ldlt().solve(Vec3((allowed - into) * push));
    }
  } else if (f < c_.joint_contact_force_limit - 2.0) {  // (2 N below: no chatter at the limit)
    jcv_ = -jc_ / c_.joint_contact_relax_s;
    const double fastest = jcv_.cwiseAbs().maxCoeff();
    if (fastest > 0.05) jcv_ *= 0.05 / fastest;     // (relaxing at most 0.05 rad/s: not back into a contact fast)
  }
  jc_ += jcv_ * h;
  const Vec7 qr = jq_ + jc_, dqr = jdq_ + jcv_;
  if ((qr - in.m.q).cwiseAbs().maxCoeff() > c_.joint_track_max) enterStopping(FaultCode::Tracking);
  jddq_ = u;
  return jointLaw(in, qr, dqr, u);
}

TickOut Core::tick(const TickIn& in) {
  ++tick_;
  TickOut out;
  const bool finite = in.m.q.allFinite() && in.m.dq.allFinite() && in.m.J.allFinite() && in.m.M.allFinite() &&
                      in.m.pos.allFinite() && in.m.quat.allFinite();
  if (!finite || robot_error_.load(std::memory_order_relaxed)) {
    if (fault_ == FaultCode::None) fault_ = finite ? FaultCode::RobotError : FaultCode::NonFinite;
    mode_ = Mode::Fault;
  }
  if (mode_ == Mode::Fault) {
    out.tau = osc_.tauPrev();
    out.finish = true;
    if (in_dec_ == 0) publish(in);
    in_dec_ = (in_dec_ + 1) % D_;
    return out;
  }
  ControlPacket ctl;
  while (controls_.pop(&ctl)) control(ctl, in);
  if (shutdown.load(std::memory_order_relaxed) && (mode_ == Mode::Episode || mode_ == Mode::Moving || mode_ == Mode::Joint))
    enterStopping(FaultCode::None);  // Ctrl-C / Shutdown: stop, hold, then the backend ends control
  // guards
  const double ratio = velocityRatio(c_, in.m.q, in.m.dq);
  jv_max_ = std::max(jv_max_, ratio);
  if (ratio >= c_.velocity_guard_ratio && mode_ != Mode::Stopping) enterStopping(FaultCode::JointVelocity);
  for (int i = 0; i < 7; ++i)
    if ((in.m.q[i] < c_.q_lim[i][0] + c_.position_guard_margin || in.m.q[i] > c_.q_lim[i][1] - c_.position_guard_margin) &&
        mode_ != Mode::Stopping)
      enterStopping(FaultCode::JointPosition);

  // the newest command of this snapshot (older ones: stale)
  CommandPacket cmd, tmp;
  bool have = false;
  while (commands_.pop(&tmp)) {
    if (mode_ == Mode::Episode && awaiting_ && tmp.seq == seq_) {
      cmd = tmp;
      have = true;
    } else {
      ++stale_;
    }
  }

  JointCommandPacket jcmd, jtmp;
  bool jhave = false;
  while (joints_.pop(&jtmp)) {
    if (mode_ == Mode::Joint && awaiting_ && jtmp.seq == seq_) {
      jcmd = jtmp;
      jhave = true;
    } else {
      ++stale_;
    }
  }

  if (in_dec_ == 0) {  // a period boundary: the snapshot
    if (mode_ == Mode::Joint && jstaged_) {  // the staged decision starts here (the snapshot shows its start state)
      ju_ = jstage_u_;
      jkind_ = JointKind::Accel;
      jstaged_ = false;
    }
    if (mode_ == Mode::Joint) awaiting_ = true;
    if (mode_ == Mode::Episode) {
      ref_snap_ = osc_.refState();
      persist_snap_ = osc_.persist();
      awaiting_ = true;
    }
    publish(in);
  }
  switch (mode_) {
    case Mode::Episode:
      if (awaiting_ && have) {
        last_latency_ = static_cast<uint32_t>(in_dec_);
        applyDecision(cmd, in);
        awaiting_ = false;
      } else if (awaiting_ && in_dec_ >= budget_) {
        last_latency_ = static_cast<uint32_t>(budget_ + 1);
        if (episode_reset_) {  // not even the first decision came: keep holding, count it
          ++misses_;
          if (++consecutive_misses_ >= c_.max_consecutive_misses) enterStopping(FaultCode::Deadline);
        } else {
          applyBrake(in, true);
        }
        awaiting_ = false;
      }
      break;
    case Mode::Joint:
      if (awaiting_ && jhave) {
        last_latency_ = static_cast<uint32_t>(in_dec_);
        applyJoint(jcmd, in);
        consecutive_misses_ = 0;
        awaiting_ = false;
      } else if (awaiting_ && in_dec_ >= budget_) {  // missed: the reference brakes for it — a path goes on (its
        last_latency_ = static_cast<uint32_t>(budget_ + 1);  // points reach ahead and it ends at rest; braking it for one
        ++misses_;                                         // late answer jolted the arm, 2026-12-13); counted either way
        if (jkind_ != JointKind::Path) jointBrake();
        if (++consecutive_misses_ >= c_.max_consecutive_misses) enterStopping(FaultCode::Deadline);
        awaiting_ = false;
      }
      break;
    case Mode::Stopping:
      if (stop_anchor_) {  // a persistent reference at rest where the TCP is: the controller's damping stops it
        osc_.setReference({in.m.pos, Vec3::Zero(), Vec3::Zero(), in.m.quat});
        osc_.anchorJoints();
        osc_.setPersist(true);
        osc_.startDecision(Vec6::Zero(), in.m, 0.0);
        stop_anchor_ = false;
      }
      if (in_dec_ == 0) {
        const bool rest = in.m.v.norm() < c_.rest_speed && in.m.w.norm() < c_.rest_angular_speed;
        rest_count_ = rest ? rest_count_ + 1 : 0;
        if (rest_count_ >= c_.rest_decisions) enterHold(in);
      }
      break;
    default:
      break;
  }

  OscStats st;
  if (float_mode) {  // diagnostics: no controller, only Coriolis (gravity is the robot's own)
    bool cl, li;
    double rq;
    out.tau = limitTorque(in.m.coriolis, osc_.tauPrev(), c_.osc.tau_max, c_.osc.torque_rate * c_.osc.h, &cl, &li, &rq);
    osc_.reset(out.tau);
  } else if (mode_ == Mode::Joint) {
    bool clamped, limited;
    double req;
    const Vec7 tau = limitTorque(jointTick(in), osc_.tauPrev(), c_.osc.tau_max, c_.osc.torque_rate * c_.osc.h,
                                 &clamped, &limited, &req);
    osc_.reset(tau);  // a protective stop's controller starts from this torque
    out.tau = tau;
    st.clamped = clamped;
    st.limited = limited;
  } else if (mode_ == Mode::Moving) {
    bool clamped, limited;
    double req;
    const Vec7 tau = limitTorque(jointMove(in), osc_.tauPrev(), c_.osc.tau_max, c_.osc.torque_rate * c_.osc.h,
                                 &clamped, &limited, &req);
    osc_.reset(tau);  // the controller starts from this torque when the move ends
    out.tau = tau;
    st.clamped = clamped;
    st.limited = limited;
    // done: settled at the target, or the trajectory's time + 3 s passed (friction can leave a light wrist joint a few
    // mrad short under the mass-weighted gains) — then hold where it is
    if (settle_t_ >= c_.goto_settle_s || move_t_ >= move_T_ + 3.0) enterHold(in);
  } else {
    out.tau = osc_.tick(in.m, &st);
  }
  if (st.clamped) ++sat_ticks_;
  if (st.limited) ++rate_ticks_;
  if (!out.tau.allFinite()) {
    fault_ = FaultCode::NonFinite;
    mode_ = Mode::Fault;
    out.tau = Vec7::Zero();
    out.finish = true;
  }
  if (telemetry) {
    double* r = telemetry->next();
    int k = 0;
    auto put = [&](const auto& v) {
      for (int i = 0; i < static_cast<int>(v.size()); ++i) r[k++] = v[i];
    };
    auto one = [&](double x) { r[k++] = x; };
    one(in.t);
    one(in.period);
    one(static_cast<double>(mode_));
    one(in.robot_mode);
    one(in.success_rate);
    put(in.m.q);
    put(in.m.dq);
    put(in.q_d);
    put(in.dq_d);
    put(in.tau_J);
    put(in.tau_J_d);
    put(in.dtau_J);
    put(in.tau_ext);
    put(in.f_ext);
    put(in.m.coriolis);
    put(in.m.pos);
    put(in.m.quat);
    put(in.m.v);
    put(in.m.w);
    put(st.ref.pos);
    put(st.ref.quat);
    put(st.ref.v);
    put(st.ref.w);
    put(st.e);
    put(st.ed);
    put(st.f_ff);
    put(st.f_fb);
    put(st.tau_task);
    put(st.tau_null);
    put(st.tau_req);
    put(out.tau);
    put(st.lam_diag);
    put(Vec7(in.m.M.diagonal()));
    one(st.clamped ? 1.0 : 0.0);
    one(st.limited ? 1.0 : 0.0);
    const bool joint = mode_ == Mode::Joint;
    const Vec7 zero = Vec7::Zero();
    put(joint ? jq_ : zero);
    put(joint ? jdq_ : zero);
    put(joint ? jddq_ : zero);
    put(joint ? jc_ : zero);
    one(static_cast<double>(tick_));
    telemetry->commit();
  }
  if (++in_dec_ == D_) {
    in_dec_ = 0;
    ++period_;
    if (mode_ == Mode::Episode || mode_ == Mode::Joint) ++seq_;
  }
  return out;
}

}  // namespace sm

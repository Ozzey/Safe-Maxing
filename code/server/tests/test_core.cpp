// The core against the mock plant, tick by tick (no threads, no clock): the hold, the episode's decision clock
// (snapshot → command → applied; a missed decision → the brake; consecutive misses → stop, fault), the guards, the
// joint move, the command validation.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>

#include "sm/backend.hpp"

using namespace sm;

static int failures = 0;
#define CHECK(cond, ...)                \
  do {                                  \
    if (!(cond)) {                      \
      std::printf("FAIL: " __VA_ARGS__); \
      std::printf("\n");                \
      ++failures;                       \
    }                                   \
  } while (0)

struct Rig {
  Config c;
  Core core;
  MockPlant plant;
  double t = 0;
  explicit Rig(const Config& cfg, const Vec7& q0) : c(cfg), core(cfg), plant(cfg, q0) { core.begin(plant.input(0)); }
  TickOut step() {
    const TickOut o = core.tick(plant.input(t));
    plant.step(o.tau, c.osc.h);
    t += c.osc.h;
    return o;
  }
  StatePacket last() { return core.state.load(); }
};

static ControlPacket control(ControlOp op) {
  ControlPacket p;
  std::memset(&p, 0, sizeof p);
  p.magic = kControlMagic;
  p.version = kProtocolVersion;
  p.op = static_cast<uint16_t>(op);
  return p;
}

static CommandPacket command(uint64_t seq, const Vec6& u) {
  CommandPacket p;
  std::memset(&p, 0, sizeof p);
  p.magic = kCommandMagic;
  p.version = kProtocolVersion;
  p.seq = seq;
  for (int i = 0; i < 6; ++i) p.u[i] = u[i];
  p.grip = 1.0;
  return p;
}

int main() {
  const Config c = loadConfig(SM_SPEC);
  const Vec7 home = (Vec7() << 0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785).finished();
  const int D = c.decisionTicks(), B = c.budgetTicks();
  const int D_cfg = static_cast<int>(c.osc.T / c.osc.h + 0.5), B_cfg = static_cast<int>(c.budget_s / c.osc.h + 0.5);
  CHECK(D == D_cfg && B == B_cfg && D > B, "decision %d ticks, budget %d ticks (fr3.yaml: %d / %d)", D, B, D_cfg, B_cfg);
  const uint64_t K = std::max<uint64_t>(2, static_cast<uint64_t>(0.2 / c.osc.T + 0.5));  // 0.2 s of decisions

  {  // hold: the TCP stays where it was
    Rig r(c, home);
    const Vec3 p0 = r.plant.input(0).m.pos;
    for (int i = 0; i < 2000; ++i) r.step();
    const double drift = (r.plant.input(0).m.pos - p0).norm();
    CHECK(r.core.mode() == Mode::Hold && drift < 1e-4, "hold drift %.2e m (mode %d)", drift, (int)r.core.mode());
  }
  {  // an episode: a snapshot every decision, decisions applied when they arrive, a missing one braked
    Rig r(c, home);
    ControlPacket st = control(ControlOp::StartEpisode);
    for (int i = 0; i < 7; ++i) st.posture[i] = home[i] + 0.01;
    r.core.pushControl(st);
    r.step();  // the episode starts and decision 0's snapshot is published
    StatePacket s = r.last();
    CHECK(s.mode == (uint16_t)Mode::Episode && s.seq == 0 && s.persist == 0 && std::abs(s.posture[0] - 0.01) < 1e-12,
          "episode start snapshot: mode %u seq %llu persist %u posture %.3f", s.mode, (unsigned long long)s.seq,
          s.persist, s.posture[0]);
    const Vec3 p0 = r.plant.input(0).m.pos;
    Vec6 u = Vec6::Zero();
    u[0] = 1.0;  // +x 1 m/s²
    for (uint64_t k = 0; k < K; ++k) {  // 0.2 s of decisions, each answered 2 ticks after its snapshot
      r.step();
      r.core.pushCommand(command(k, u));
      for (int i = 0; i < D - 1; ++i) r.step();
    }
    s = r.last();
    const double moved = r.plant.input(0).m.pos[0] - p0[0];
    // 0.2 s at 1 m/s² from rest: ½ a t² = 0.02 m nominal (the first decision ramps in, each applied 2 ms late)
    CHECK(s.seq == K && s.deadline_misses == 0 && s.last_latency_ticks == 2 && moved > 0.012 && moved < 0.022,
          "decisions: seq %llu, misses %u, latency %u ticks, moved %.4f m", (unsigned long long)s.seq,
          s.deadline_misses, s.last_latency_ticks, moved);
    // decision K never comes: braked at the budget, counted
    for (int i = 0; i < D; ++i) r.step();
    s = r.last();
    CHECK(s.deadline_misses == 1 && s.last_latency_ticks == (uint32_t)B + 1, "missed decision: misses %u latency %u",
          s.deadline_misses, s.last_latency_ticks);
    // a stale command (an old seq) is not applied
    r.core.pushCommand(command(0, u));  // an old seq
    r.step();
    for (int i = 0; i < D - 1; ++i) r.step();
    s = r.last();
    CHECK(s.stale_commands >= 1, "stale command not counted (%u)", s.stale_commands);
    // misses in a row → stop, fault Deadline, then hold at rest
    for (int i = 0; i < D * (c.max_consecutive_misses + 2); ++i) r.step();
    s = r.last();
    CHECK(s.fault == (uint8_t)FaultCode::Deadline, "fault after consecutive misses: %u", s.fault);
    for (int i = 0; i < 3000 && r.core.mode() != Mode::Hold; ++i) r.step();
    const Vec6 tw = r.plant.input(0).m.J * r.plant.dq;
    CHECK(r.core.mode() == Mode::Hold && tw.head<3>().norm() < c.rest_speed, "stop → hold at rest (mode %d, %.4f m/s)",
          (int)r.core.mode(), tw.head<3>().norm());
    // no new episode while the fault stands; ClearFault in hold lifts it
    r.core.pushControl(control(ControlOp::StartEpisode));
    r.step();
    CHECK(r.core.mode() == Mode::Hold, "an episode started over a fault");
    r.core.pushControl(control(ControlOp::ClearFault));
    r.step();
    r.core.pushControl(control(ControlOp::StartEpisode));
    r.step();
    CHECK(r.core.mode() == Mode::Episode, "no episode after ClearFault");
  }
  {  // the joint-velocity guard
    Rig r(c, home);
    r.plant.dq[3] = 1.25;  // joint 4 at its rectangular limit
    r.step();
    CHECK(r.core.mode() == Mode::Stopping && r.last().fault == (uint8_t)FaultCode::JointVelocity,
          "velocity guard: mode %d fault %u", (int)r.core.mode(), r.last().fault);
  }
  {  // the joint move: to a target, then hold
    Rig r(c, home);
    ControlPacket g = control(ControlOp::Goto);
    Vec7 q1 = home;
    q1[0] += 0.3;
    q1[3] += 0.2;
    for (int i = 0; i < 7; ++i) g.q_target[i] = q1[i];
    g.duration = 0.0;
    r.core.pushControl(g);
    double peak = 0;
    int i = 0;
    for (; i < 10000; ++i) {
      r.step();
      peak = std::max(peak, r.plant.dq.cwiseAbs().maxCoeff());
      if (i > 10 && r.core.mode() == Mode::Hold) break;
    }
    const double err = (r.plant.q - q1).cwiseAbs().maxCoeff();
    CHECK(r.core.mode() == Mode::Hold && err < c.goto_tolerance && peak < 1.1 * c.goto_peak_velocity,
          "goto: mode %d, error %.4f rad, peak %.3f rad/s, %d ticks", (int)r.core.mode(), err, peak, i);
    ControlPacket bad = control(ControlOp::Goto);  // a target beyond the joint limits is refused
    for (int j = 0; j < 7; ++j) bad.q_target[j] = home[j];
    bad.q_target[5] = 4.7;
    r.core.pushControl(bad);
    r.step();
    CHECK(r.core.mode() == Mode::Hold, "goto beyond the limits accepted");
  }
  {  // the joint episode (HACS): staged Accel decisions = the exact double integrator on the reference; a path; a miss
    Rig r(c, home);
    r.core.pushControl(control(ControlOp::StartJoint));
    r.step();  // the joint episode starts and snapshot 0 is published (the reference at the joints, at rest)
    StatePacket s = r.last();
    CHECK(s.mode == (uint16_t)Mode::Joint && s.seq == 0, "joint start: mode %u seq %llu", s.mode,
          (unsigned long long)s.seq);
    auto joint = [](uint64_t seq, JointKind kind) {
      JointCommandPacket p;
      std::memset(&p, 0, sizeof p);
      p.magic = kJointMagic;
      p.version = kProtocolVersion;
      p.kind = static_cast<uint16_t>(kind);
      p.seq = seq;
      p.grip = 1.0;
      return p;
    };
    Vec7 u = Vec7::Zero();
    u[0] = 1.0;
    u[3] = -0.5;
    Vec7 q = Vec7(s.q_ref), v = Vec7::Zero(), held = Vec7::Zero();  // the predicted reference at the next snapshot
    const double T = c.osc.T;
    double worst = 0;
    for (uint64_t k = 0; k < 10; ++k) {  // a staged decision every 5 periods, the same input held in between
      JointCommandPacket p = joint(k, JointKind::Accel);
      const bool decide = k % 5 == 0;
      for (int i = 0; i < 7; ++i) p.u[i] = decide ? u[i] * (k == 0 ? 1.0 : -1.0) : held[i];
      p.flags = decide ? 2u : 0u;
      for (int i = 0; i < D; ++i) {
        if (i == 3) r.core.pushJoint(p);
        r.step();
      }
      // this period ran on `held`; a staged input starts at the next period's first tick
      q += v * T + 0.5 * held * T * T;
      v += held * T;
      if (decide)
        for (int i = 0; i < 7; ++i) held[i] = p.u[i];
      s = r.last();
      worst = std::max({worst, (Vec7(s.q_ref) - q).cwiseAbs().maxCoeff(), (Vec7(s.dq_ref) - v).cwiseAbs().maxCoeff()});
    }
    CHECK(worst < 1e-9 && s.deadline_misses == 0, "staged decisions: reference off the double integrator by %.2e "
          "(misses %u)", worst, s.deadline_misses);
    const double track = (Vec7(s.q_ref) - r.plant.q).cwiseAbs().maxCoeff();
    CHECK(track < c.joint_track_max, "joint tracking %.4f rad", track);
    // a path: from the reference to a point 0.1 rad on joint 0, 0.3 s away; held there after it
    const uint64_t k0 = s.seq;
    JointCommandPacket path = joint(k0, JointKind::Path);
    const Vec7 goal = Vec7(s.q_ref) + (Vec7() << 0.1, 0, 0, 0, 0, 0, 0).finished();
    path.n = 15;
    path.dt = T;
    for (int k = 0; k < 15; ++k)
      for (int i = 0; i < 7; ++i) path.points[7 * k + i] = s.q_ref[i] + (goal[i] - s.q_ref[i]) * (k + 1) / 15.0;
    for (uint64_t k = k0; k < k0 + 30; ++k) {
      JointCommandPacket p = k == k0 ? path : joint(k, JointKind::Brake);
      if (k > k0) {  // the path re-sent from each snapshot: the points still ahead
        p = path;
        p.seq = k;
        const int gone = static_cast<int>(k - k0);
        p.n = std::max(0, 15 - gone);
        for (int j = 0; j < static_cast<int>(p.n); ++j)
          for (int i = 0; i < 7; ++i) p.points[7 * j + i] = path.points[7 * (j + gone) + i];
        if (p.n == 0) p = joint(k, JointKind::Brake);
      }
      for (int i = 0; i < D; ++i) {
        if (i == 2) r.core.pushJoint(p);
        r.step();
      }
    }
    s = r.last();
    CHECK((Vec7(s.q_ref) - goal).cwiseAbs().maxCoeff() < 1e-9 && Vec7(s.dq_ref).cwiseAbs().maxCoeff() < 1e-9 &&
              s.mode == (uint16_t)Mode::Joint,
          "path: reference %.2e rad from its end, %.2e rad/s", (Vec7(s.q_ref) - goal).cwiseAbs().maxCoeff(),
          Vec7(s.dq_ref).cwiseAbs().maxCoeff());
    // no decision: braked, counted; misses in a row → protective stop
    for (int i = 0; i < D * (c.max_consecutive_misses + 2); ++i) r.step();
    s = r.last();
    CHECK(s.deadline_misses >= (uint32_t)c.max_consecutive_misses && s.fault == (uint8_t)FaultCode::Deadline,
          "joint misses: %u, fault %u", s.deadline_misses, s.fault);
  }
  for (const double secs : {1.0, 2.0, 3.0, 6.0})
  for (const bool backoff : {true, false}) {  // contact: a table 2 cm under the hand, pressed by a path 6 cm down
    Config cc = c;
    if (!backoff) cc.joint_contact_force_limit = 0.0;
    cc.joint_track_max = 1.0;  // (the table is virtual: the plant goes through it; no tracking stop here)
    Rig r(cc, home);
    r.core.pushControl(control(ControlOp::StartJoint));
    r.step();
    const double z0 = r.plant.input(0).m.pos[2] - 0.02;
    // a joint target 6 cm lower (least squares on the TCP's linear Jacobian)
    const Mat67 J = r.plant.input(0).m.J;
    const Eigen::Matrix<double, 3, 7> Jl = J.topRows<3>();
    const Vec7 dq = Jl.transpose() * (Jl * Jl.transpose()).ldlt().solve(Vec3(0, 0, -0.06));
    const Vec7 qa = Vec7(r.last().q_ref), qb = qa + dq;
    double fmax = 0, fend = 0;
    const int T = static_cast<int>((secs + 2.0) / c.osc.T);
    for (int k = 0; k < T; ++k) {
      const StatePacket s = r.last();
      JointCommandPacket p;
      std::memset(&p, 0, sizeof p);
      p.magic = kJointMagic;
      p.version = kProtocolVersion;
      p.kind = static_cast<uint16_t>(JointKind::Path);
      p.seq = s.seq;
      p.grip = 1.0;
      p.flags = 1u;  // anchored
      p.dt = c.osc.T;
      p.n = 3;
      for (int j = 0; j < 3; ++j) {  // the path: qa -> qb over the first second, then held at qb
        const double x = std::min(1.0, (k + j) * c.osc.T / secs);
        const Vec7 q = qa + (qb - qa) * x;
        for (int i = 0; i < 7; ++i) p.points[7 * j + i] = q[i];
      }
      for (int i = 0; i < D; ++i) {
        if (i == 1) r.core.pushJoint(p);
        TickIn in = r.plant.input(r.t);
        const double pen = z0 - in.m.pos[2];
        in.f_ext.setZero();
        if (pen > 0) in.f_ext[2] = -5000.0 * pen;  // pressing down reads -z (the teleop's convention)
        const TickOut o = r.core.tick(in);
        r.plant.step(o.tau, c.osc.h);
        r.t += c.osc.h;
        fmax = std::max(fmax, std::abs(in.f_ext[2]));
        fend = std::abs(in.f_ext[2]);
      }
    }
    std::printf("contact at %.1f cm/s, %s: force max %.1f N, end %.1f N\n", 6.0 / secs, backoff ? "back-off" : "none    ", fmax, fend);
    if (backoff && secs >= 2.0)  // (a placing approach, <= 3 cm/s: below the 25 N reflex; settles near the 15 N limit)
      CHECK(fmax < 25.0 && fend > 10.0 && fend < 20.0, "contact back-off at %.1f cm/s: max %.1f N, end %.1f N",
            6.0 / secs, fmax, fend);
    if (!backoff) CHECK(fend > 50.0, "without the back-off the press should grow: %.1f N", fend);
  }
  {  // telemetry: a ring of the newest ticks; a range of ticks saved (float32) if still in it
    Rig r(c, home);
    Telemetry tel(500);
    r.core.telemetry = &tel;
    for (int i = 0; i < 1200; ++i) r.step();
    bool complete = false;
    size_t written = 0;
    const std::string path = "/tmp/sm_test_telemetry_" + std::to_string(::getpid()) + ".bin";
    const bool ok = tel.saveTicks(path, 900, 1100, &complete, &written);
    const double last_tick = tel.buf[((tel.n - 1) % tel.rows) * Telemetry::kCols + Telemetry::kCols - 1];
    CHECK(ok && complete && written == 201 && tel.n == 1200 && last_tick >= 1200,
          "telemetry range: ok %d complete %d rows %zu (n %zu, last tick %.0f)", ok, complete, written, tel.n.load(), last_tick);
    tel.saveTicks(path, 100, 300, &complete, &written);  // overwritten long ago
    CHECK(!complete && written == 0, "an overwritten range: complete %d rows %zu", complete, written);
    std::remove(path.c_str());
    std::remove((path + ".json").c_str());
  }
  {  // command validation
    Core core(c);
    Comm comm(core, c);
    Vec6 u = Vec6::Zero();
    CHECK(comm.valid(command(0, u)), "a valid command rejected");
    u[3] = 2.6;  // above the rotation input limit 2.5: accepted (the controller clamps it, as the trained one)
    CHECK(comm.valid(command(0, u)), "an input the controller would clamp was rejected");
    u[3] = 11.0;  // absurd
    CHECK(!comm.valid(command(0, u)), "an absurd input accepted");
    CommandPacket p = command(0, Vec6::Zero());
    p.u[1] = NAN;
    CHECK(!comm.valid(p), "a NaN accepted");
    p = command(0, Vec6::Zero());
    p.grip = 0.3;
    CHECK(!comm.valid(p), "a gripper value other than ±1 accepted");
    p = command(0, Vec6::Zero());
    p.flags = kRefSet;
    p.ref_quat[0] = 0.5;
    CHECK(!comm.valid(p), "a non-unit reference quaternion accepted");
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "all core checks passed", failures);
  return failures ? 1 : 0;
}

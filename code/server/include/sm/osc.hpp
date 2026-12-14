// The virtual-acceleration operational-space controller of the simulated benchmark it was ported from (its
// VirtualAccelOSCAction, 100 Hz profile "100hz_1khz", and its feedback cap), at the robot's 1 kHz torque interface.
// (HACS uses it as the hold and protective-stop controller, Mode::Hold and Mode::Stopping; its episodes run
// Mode::Joint.) The law:
//
//   τ = lim( Jᵀ (Λ ü_ref + carried(cap(Λ (K_p e + K_d ė)), Λ d φ)) + Nᵀ (k_n (q_null − q) − d_n M q̇) + c(q, q̇) )
//
// One decision = one virtual acceleration u (6, base frame) held until the next; the reference restarts from the
// measured TCP state at a decision (free motion) or persists (contact paths: an exact double integrator under u). The
// acceleration step between decisions is blended (ramp + velocity-returning lobe) unless the reference persists; the
// feedback demand a restart would drop is carried and blended out; the torque is clamped and rate limited.
//
// One extension for the real loop (the simulator applied a decision at its state's instant): a decision computed on
// the state snapshot at t_k reaches the server δ later (≤ the decision budget). A persistent reference is continued
// from its value at t_k (the snapshot's, or the decision's placement) as if u had been applied at t_k — advanced by δ
// under u — so the reference stays the abstraction's nominal trajectory; a free decision restarts from the state
// measured when it is applied, as in the simulator. δ = 0 reduces startDecision to process_actions exactly.
//
// Latency compensation (free decisions, controller.latency_compensation): during the δ before a decision arrives the
// previous input ũ_prev still runs, so the velocity at the next snapshot would be off by (ũ_prev − u) δ. The decision is
// realised as ũ = u + (u − ũ_prev) δ / (Δ − δ) for the rest of its period — the velocity at the next snapshot is then the
// abstraction's v + u Δ, the position off by ½ Δ δ |u − ũ_prev| — clamped to the input limit (where the clamp binds the
// compensation is partial). The recursion over decisions converges for δ < Δ/2 (the budget). A persistent reference
// needs none: it already runs the nominal trajectory from the snapshot.
#pragma once

#include "sm/kinematics.hpp"
#include "sm/math.hpp"

namespace sm {

struct OscParams {
  Vec6 kp, kd;           // 1/s², 1/s (kd = 2 ζ √kp)
  double kn = 20, dn = 4;  // N m/rad; 1/s (mass-weighted)
  Caps caps{15, 3, 20, 3.5};
  double ramp = 0.005;   // s (0: no ramp)
  double T = 0.01;       // s, one decision
  double h = 0.001;      // s, one servo tick
  bool restart_carry = true;
  bool coriolis = true;
  bool latency_compensation = true;  // see startDecision
  Vec6 input_limit;
  Vec7 tau_max;
  double torque_rate = 950.0;  // N m/s
  // tracking: joint — the reference is realised by a joint reference q_r that follows it (damped least squares on the
  // Jacobian at q_r, a closed-loop pull of FK(q_r) onto it, a null-space pull toward the posture) and the joint
  // impedance law of the goto move, τ = K (q_r − q) + D (q̇_r − q̇) + M q̈_r + c: on the robot the task-space law's
  // capped feedback (15 N / 3 N m) does not overcome the joints' friction, so the arm lagged the model (2026-11-24)
  // friction compensation: τ += f_c ⊙ tanh(q̇_d / ε), q̇_d the joints' velocity the reference asks for (damped least
  // squares of its twist, plus its acceleration over `lead`): the game's model is frictionless; on the robot a free
  // decision restarts the reference from the measured state, so the feedback never builds up past the joints' friction
  // (the wrist did not turn, 2026-11-24)
  Vec7 friction = Vec7::Zero();  // N m (0: off)
  // joint velocity assist: τ += K_v ⊙ (q̇_d − q̇), q̇_d as above: the task law gives the wrist almost no torque (its
  // rotational Λ about the approach is ~0.003 kg m²), so the hand's rotation lagged the model by 2–3 of the game's
  // velocity cells after 0.2 s and every action was refused (2026-11-24); a damping toward the reference's joint
  // velocity cannot run away
  Vec7 vel_assist = Vec7::Zero();  // N m s/rad (0: off)
  double assist_kp = 0.0;          // 1/s: q̇_d also pulls toward the reference's pose (its error e × this): the assist
                                   // then tracks the reference's orientation, not only its rate (the hand's yaw drifted
                                   // out of its ±0.05 rad box while joint 7 sat in its friction, run 20261124-172316)
  double friction_eps = 0.02;    // rad/s
  double friction_lead = 0.02;   // s
  bool joint_tracking = false;
  Vec7 jkp = Vec7::Zero(), jzeta = Vec7::Ones(), jdmax = Vec7::Zero();  // N m/rad; damping ratio; N m s/rad bound
  double ik_gain = 20.0;     // 1/s
  double ik_damping = 0.01;  // damped least squares λ
  double ik_null = 2.0;      // 1/s
  double ddq_max = 20.0;     // rad/s²: the feedforward acceleration bound
  double null_vmax = 0.3;    // rad/s: the null-space pull's largest joint speed (a posture far from the joints — 1 rad
                             // on joint 7 at 2 /s — tripped the robot's joint_velocity_violation reflex, 2026-11-25)
  Vec7 dq_max = Vec7::Constant(1.0);  // rad/s: the joint reference's velocity bound (80 % of joints.velocity_limits)
  Kinematics kin;
};

struct Measured {
  Vec3 pos, v, w;  // TCP, base frame
  Quat quat;       // (w, x, y, z)
  Vec7 q, dq;
  Mat67 J;         // TCP Jacobian, base frame
  Mat7 M;          // joint-space mass matrix
  Vec7 coriolis;
};

struct RefState {
  Vec3 pos = Vec3::Zero(), v = Vec3::Zero(), w = Vec3::Zero();
  Quat quat = Quat(1, 0, 0, 0);
};

struct OscStats {
  bool clamped = false, limited = false;
  double req = 0, sat = 0;  // requested change (N m), max |τ|/τ_max
  Vec6 e = Vec6::Zero(), ed = Vec6::Zero();      // pose error, velocity error (reference − measured)
  Vec6 f_ff = Vec6::Zero(), f_fb = Vec6::Zero();  // feedforward / feedback wrench
  Vec7 tau_task = Vec7::Zero();                   // Jᵀ (f_ff + f_fb)
  Vec7 tau_null = Vec7::Zero();                   // the projected null-space torque
  Vec7 tau_req = Vec7::Zero();                    // the law's torque before the clamp and the rate limit
  Vec6 lam_diag = Vec6::Zero();                   // diag Λ
  RefState ref;                                   // the reference this tick used
};

class Osc {
 public:
  explicit Osc(const OscParams& p) : p_(p) {
    posture_.setZero();
    lam_.setIdentity();
    reset(Vec7::Zero());
  }

  /// An episode's start (VirtualAccelOSCAction.reset): nothing carried, inputs zero, persistence off. The torque is
  /// NOT reset (the robot's last command continues; the rate limit starts from it).
  void reset(const Vec7& tau_prev);
  RefState refState() const;
  void setReference(const RefState& r);  // set_reference: reference placed, its rotation offset cleared
  void setPersist(bool on) { persist_ = on; }
  void setPosture(const Vec7& q) { posture_ = q; }
  /// Joint tracking: the joint reference restarts at the measured joints (the reference was placed at the measured
  /// state: hold, a stop). Otherwise it is continuous across decisions (HERMES' Franka executor).
  void anchorJoints() { anchor_ = true; }
  bool persist() const { return persist_; }
  const Vec7& posture() const { return posture_; }
  const Vec7& tauPrev() const { return tau_prev_; }
  const Vec6& input() const { return a_cur_; }

  /// A decision's start (process_actions) with its input u, at the measured state s, δ seconds after its snapshot.
  void startDecision(const Vec6& u, const Measured& s, double delta);
  /// One servo tick (apply_actions): the torque command; the reference advances by h.
  Vec7 tick(const Measured& s, OscStats* st = nullptr);

 private:
  Vec6 feedback(const Vec3& p_ref, const Quat& q_ref, const Vec3& v_ref, const Vec3& w_ref, const Measured& s) const;
  void syncRun();

  OscParams p_;
  Vec3 p_ref_, v_ref_, th_ref_, w_ref_;
  Quat q0_;
  Vec3 p_run_, v_run_, th_run_, w_run_;
  Quat q0_run_;
  Vec6 a_prev_, a_cur_, carry_;
  double t_ = 0;
  bool fresh_ = true, have_lam_ = false, persist_ = false;
  Mat6 lam_;
  Vec7 tau_prev_, posture_;
  Vec7 q_r_ = Vec7::Zero(), dq_r_ = Vec7::Zero();  // joint tracking: the joint reference
  bool anchor_ = true;                               // … re-anchored to the measured joints at the next tick
  Vec7 jointLaw(const Measured& s, const Quat& q_ref);
};

}  // namespace sm

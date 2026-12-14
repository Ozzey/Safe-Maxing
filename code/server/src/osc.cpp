#include "sm/osc.hpp"

namespace sm {

void Osc::reset(const Vec7& tau_prev) {
  a_prev_.setZero();
  a_cur_.setZero();
  carry_.setZero();
  persist_ = false;
  fresh_ = true;
  t_ = 0;
  tau_prev_ = tau_prev;
  p_ref_.setZero();
  v_ref_.setZero();
  th_ref_.setZero();
  w_ref_.setZero();
  q0_ = Quat(1, 0, 0, 0);
  anchor_ = true;
  syncRun();
}

RefState Osc::refState() const { return {p_ref_, v_ref_, w_ref_, quatMul(quatFromRotvec(th_ref_), q0_)}; }

void Osc::setReference(const RefState& r) {
  p_ref_ = r.pos;
  v_ref_ = r.v;
  w_ref_ = r.w;
  q0_ = r.quat;
  th_ref_.setZero();
}

Vec6 Osc::feedback(const Vec3& p_ref, const Quat& q_ref, const Vec3& v_ref, const Vec3& w_ref,
                   const Measured& s) const {
  Vec6 e, ed;
  e << p_ref - s.pos, quatBoxMinus(q_ref, s.quat);
  ed << v_ref - s.v, w_ref - s.w;
  return p_.kp.cwiseProduct(e) + p_.kd.cwiseProduct(ed);
}

void Osc::syncRun() {
  p_run_ = p_ref_;
  v_run_ = v_ref_;
  th_run_ = th_ref_;
  w_run_ = w_ref_;
  q0_run_ = q0_;
}

void Osc::startDecision(const Vec6& u_in, const Measured& s, double delta) {
  Vec6 u = u_in.cwiseMin(p_.input_limit).cwiseMax(-p_.input_limit);
  if (p_.latency_compensation && !persist_ && delta > 0.0 && delta < 0.5 * p_.T)
    u = (u + (u - a_cur_) * (delta / (p_.T - delta))).cwiseMin(p_.input_limit).cwiseMax(-p_.input_limit);
  a_prev_ = a_cur_;
  a_cur_ = u;
  t_ = 0.0;
  const RefState ref = refState();
  const Quat q_run = quatMul(quatFromRotvec(th_run_), q0_run_);
  const Vec6 a_old = feedback(p_run_, q_run, v_run_, w_run_, s);
  if (persist_) {  // the reference continues (from its decision-start value, advanced by δ under u)
    p_ref_ = ref.pos + ref.v * delta + 0.5 * u.head<3>() * delta * delta;
    v_ref_ = ref.v + u.head<3>() * delta;
    q0_ = ref.quat;
    th_ref_ = ref.w * delta + 0.5 * u.tail<3>() * delta * delta;
    w_ref_ = ref.w + u.tail<3>() * delta;
  } else {  // restart from the measured state
    anchor_ = true;
    p_ref_ = s.pos;
    v_ref_ = s.v;
    q0_ = s.quat;
    th_ref_.setZero();
    w_ref_ = s.w;
  }
  Vec6 carry = Vec6::Zero();
  if (p_.restart_carry && have_lam_) {
    const Vec6 a_new = feedback(p_ref_, quatMul(quatFromRotvec(th_ref_), q0_), v_ref_, w_ref_, s);
    Vec6 c_old, c_new;
    capFeedback(lam_, a_old, p_.caps, &c_old, nullptr);
    capFeedback(lam_, a_new, p_.caps, &c_new, nullptr);
    carry = c_old - c_new;
  }
  carry_ = fresh_ ? Vec6::Zero() : carry;
  fresh_ = false;
  syncRun();
}

Vec7 Osc::tick(const Measured& s, OscStats* st) {
  const double h = p_.h;
  const Quat q_ref = quatMul(quatFromRotvec(th_ref_), q0_);
  Vec6 e, ed;
  e << p_ref_ - s.pos, quatBoxMinus(q_ref, s.quat);
  ed << v_ref_ - s.v, w_ref_ - s.w;
  const Mat67& J = s.J;
  const Eigen::LDLT<Mat7> Mldlt(s.M);
  const Eigen::Matrix<double, 7, 6> MinvJt = Mldlt.solve(J.transpose());  // M⁻¹ Jᵀ
  const Mat6 lam = (J * MinvJt).inverse();
  const Blend b = blendStep(t_, h, p_.ramp, p_.T);
  const Vec6 d_acc = persist_ ? Vec6::Zero() : Vec6(a_prev_ - a_cur_);
  const Vec6 f_ff = lam * (a_cur_ + d_acc * b.phi);
  const Vec6 a_fb = p_.kp.cwiseProduct(e) + p_.kd.cwiseProduct(ed);
  const Vec6 f_fb = carriedFeedback(lam, a_fb, carry_ * b.phi, p_.caps);
  const Vec6 f = f_ff + f_fb;
  lam_ = lam;
  have_lam_ = true;
  Vec7 tau, tau_task, tau_null_p = Vec7::Zero();
  if (p_.joint_tracking) {
    tau_task = jointLaw(s, q_ref);
    tau = tau_task;
  } else {
    tau = J.transpose() * f;
    tau_task = tau;
    // dynamically consistent null-space projector; Euclidean posture stiffness, mass-weighted damping
    const Eigen::Matrix<double, 6, 7> jbar_t = lam * MinvJt.transpose();  // Λ J M⁻¹
    const Mat7 null_t = Mat7::Identity() - J.transpose() * jbar_t;
    const Vec7 tau_null = p_.kn * (posture_ - s.q) - s.M * (p_.dn * s.dq);
    tau_null_p = null_t * tau_null;
    tau += tau_null_p;
  }
  if (p_.friction.squaredNorm() > 0.0 || p_.vel_assist.squaredNorm() > 0.0) {
    const Mat6 JJt = J * J.transpose() + 1e-4 * Mat6::Identity();
    const auto JJt_ldlt = JJt.ldlt();
    if (p_.friction.squaredNorm() > 0.0) {
      Vec6 V;
      V << v_ref_ + a_cur_.head<3>() * p_.friction_lead, w_ref_ + a_cur_.tail<3>() * p_.friction_lead;
      const Vec7 dq_d = J.transpose() * JJt_ldlt.solve(V);
      tau += p_.friction.cwiseProduct((dq_d / p_.friction_eps).array().tanh().matrix());
    }
    if (p_.vel_assist.squaredNorm() > 0.0) {
      Vec6 V;
      V << v_ref_, w_ref_;
      V += p_.assist_kp * e;
      const Vec7 dq_d = J.transpose() * JJt_ldlt.solve(V);
      tau += p_.vel_assist.cwiseProduct(dq_d - s.dq);
    }
  }
  if (p_.coriolis) tau += s.coriolis;
  const Vec7 tau_req = tau;
  bool clamped = false, limited = false;
  double req = 0.0;
  const double sat = (tau.cwiseAbs().array() / p_.tau_max.array()).maxCoeff();
  tau = limitTorque(tau, tau_prev_, p_.tau_max, p_.torque_rate * h, &clamped, &limited, &req);
  if (st) {
    st->clamped = clamped;
    st->limited = limited;
    st->req = req;
    st->sat = sat;
    st->e = e;
    st->ed = ed;
    st->f_ff = f_ff;
    st->f_fb = f_fb;
    st->tau_task = tau_task;
    st->tau_null = tau_null_p;
    st->tau_req = tau_req;
    st->lam_diag = lam.diagonal();
    st->ref = {p_ref_, v_ref_, w_ref_, q_ref};
  }
  tau_prev_ = tau;
  // advance the reference over the tick (closed form: double integrator under u plus the blend)
  const Vec6 dv = a_cur_ * h + d_acc * b.v;
  const Vec6 dp = a_cur_ * (0.5 * h * h) + d_acc * b.p;
  p_ref_ += v_ref_ * h + dp.head<3>();
  v_ref_ += dv.head<3>();
  th_ref_ += w_ref_ * h + dp.tail<3>();
  w_ref_ += dv.tail<3>();
  syncRun();
  t_ += h;
  return tau;
}

Vec7 Osc::jointLaw(const Measured& s, const Quat& q_ref) {
  const double h = p_.h;
  if (anchor_) {  // the joint reference starts where the joints are (a new reference, a restart from the measured state)
    q_r_ = s.q;
    dq_r_ = s.dq;
    anchor_ = false;
  }
  Mat4 T;
  Mat67 Jr;
  p_.kin.tcp(q_r_, &T, &Jr);
  Vec6 er, V;
  er << p_ref_ - T.block<3, 1>(0, 3), quatBoxMinus(q_ref, quatFromMatrix(T.block<3, 3>(0, 0)));
  V << v_ref_, w_ref_;
  const Vec6 Vc = V + p_.ik_gain * er;  // the reference's twist plus the pull of FK(q_r) onto the reference
  const Mat6 JJt = Jr * Jr.transpose() + p_.ik_damping * p_.ik_damping * Mat6::Identity();
  const Eigen::Matrix<double, 7, 6> Jp = Jr.transpose() * JJt.inverse();
  Vec7 dq_null = (Mat7::Identity() - Jp * Jr) * (p_.ik_null * (posture_ - q_r_));
  const double vn = dq_null.cwiseAbs().maxCoeff();
  if (vn > p_.null_vmax) dq_null *= p_.null_vmax / vn;  // a far posture is approached slowly
  Vec7 dq_new = (Jp * Vc + dq_null).cwiseMin(p_.dq_max).cwiseMax(-p_.dq_max);
  const Vec7 ddq = ((dq_new - dq_r_) / h).cwiseMin(p_.ddq_max).cwiseMax(-p_.ddq_max);
  dq_r_ = dq_new;
  q_r_ += dq_r_ * h;
  const Vec7 D = (2.0 * p_.jzeta.cwiseProduct((p_.jkp.cwiseProduct(s.M.diagonal().cwiseMax(1e-4))).cwiseSqrt()))
                     .cwiseMin(p_.jdmax);
  return p_.jkp.cwiseProduct(q_r_ - s.q) + D.cwiseProduct(dq_r_ - s.dq) + s.M * ddq;
}

}  // namespace sm

#include "sm/math.hpp"

#include <algorithm>
#include <cmath>

namespace sm {

Quat quatMul(const Quat& a, const Quat& b) {
  const double w1 = a[0], x1 = a[1], y1 = a[2], z1 = a[3];
  const double w2 = b[0], x2 = b[1], y2 = b[2], z2 = b[3];
  return Quat(w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
              w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2);
}

Quat quatConj(const Quat& q) { return Quat(q[0], -q[1], -q[2], -q[3]); }

Vec3 axisAngleFromQuat(Quat q) {
  constexpr double eps = 1.0e-6;
  if (q[0] < 0.0) q = -q;  // quat * (1 - 2 (w < 0))
  const Vec3 im = q.tail<3>();
  const double mag = im.norm();
  const double half = std::atan2(mag, q[0]);
  const double angle = 2.0 * half;
  const double s = std::abs(angle) > eps ? std::sin(half) / angle : 0.5 - angle * angle / 48.0;
  return im / s;
}

Vec3 quatBoxMinus(const Quat& q1, const Quat& q2) { return axisAngleFromQuat(quatMul(q1, quatConj(q2))); }

Quat quatFromRotvec(const Vec3& rv) {
  const double angle = rv.norm();
  Vec3 axis = rv / std::max(angle, 1e-9);
  if (angle < 1e-9) axis = Vec3(1.0, 0.0, 0.0);
  axis /= std::max(axis.norm(), 1e-9);  // quat_from_angle_axis: normalize(axis)
  const double th = angle / 2.0;
  Quat q(std::cos(th), axis[0] * std::sin(th), axis[1] * std::sin(th), axis[2] * std::sin(th));
  return q / std::max(q.norm(), 1e-9);  // normalize(cat(w, xyz))
}

Quat quatFromMatrix(const Mat3& R) {
  Eigen::Quaterniond e(R);
  e.normalize();
  Quat q(e.w(), e.x(), e.y(), e.z());
  if (q[0] < 0.0) q = -q;
  return q;
}

Mat3 matrixFromQuat(const Quat& q) {
  Eigen::Quaterniond e(q[0], q[1], q[2], q[3]);
  return e.normalized().toRotationMatrix();
}

// ------------------------------------------------------------------------------------------------ feedback cap
void capFeedback(const Mat6& lam, const Vec6& a, const Caps& c, Vec6* a_scaled, Vec6* wrench) {
  constexpr double eps = 1e-12;
  Vec6 w = lam * a;
  const double sf = std::min(1.0, c.f_cap / std::max(w.head<3>().norm(), eps));
  const double sm = std::min(1.0, c.m_cap / std::max(w.tail<3>().norm(), eps));
  Vec6 as;
  as << a.head<3>() * sf, a.tail<3>() * sm;
  w = lam * as;
  const double k = std::min(1.0, std::min(c.f_bound / std::max(w.head<3>().norm(), eps),
                                          c.m_bound / std::max(w.tail<3>().norm(), eps)));
  if (a_scaled) *a_scaled = as * k;
  if (wrench) *wrench = w * k;
}

Vec6 boundWrench(const Vec6& w, double f_bound, double m_bound) {
  constexpr double eps = 1e-12;
  const double k = std::min(1.0, std::min(f_bound / std::max(w.head<3>().norm(), eps),
                                          m_bound / std::max(w.tail<3>().norm(), eps)));
  return w * k;
}

Vec6 carriedFeedback(const Mat6& lam, const Vec6& a, const Vec6& carry, const Caps& c) {
  Vec6 w;
  capFeedback(lam, a, c, nullptr, &w);
  return boundWrench(w + lam * carry, c.f_bound, c.m_bound);
}

// ------------------------------------------------------------------------------------------------ blend
void blendAt(double t, double tau, double T, double* phi, double* i1, double* i2) {
  t = std::min(std::max(t, 0.0), T);
  if (t <= tau) {
    *phi = 1.0 - t / tau;
    *i1 = t - t * t / (2.0 * tau);
    *i2 = t * t / 2.0 - t * t * t / (6.0 * tau);
    return;
  }
  const double s = t - tau, L = T - tau, x = M_PI * s / L;
  *phi = -M_PI * tau / (4.0 * L) * std::sin(x);
  *i1 = tau / 4.0 * (1.0 + std::cos(x));
  *i2 = tau * tau / 3.0 + tau / 4.0 * (s + L / M_PI * std::sin(x));
}

Blend blendStep(double t, double h, double tau, double T) {
  if (tau <= 0.0 || tau >= T) return {0.0, 0.0, 0.0};
  double f0, v0, p0, f1, v1, p1;
  blendAt(t, tau, T, &f0, &v0, &p0);
  blendAt(t + h, tau, T, &f1, &v1, &p1);
  return {(v1 - v0) / h, v1 - v0, p1 - p0 - v0 * h};
}

Vec7 limitTorque(const Vec7& tau, const Vec7& tau_prev, const Vec7& tau_max, double step_max, bool* clamped,
                 bool* limited, double* req) {
  const Vec7 t = tau.cwiseMin(tau_max).cwiseMax(-tau_max);
  *clamped = (t.array() != tau.array()).any();
  const Vec7 d = t - tau_prev;
  *req = d.cwiseAbs().maxCoeff();
  *limited = *req > step_max;
  const double s = std::min(1.0, step_max / std::max(*req, 1e-12));
  return *limited ? Vec7(tau_prev + d * s) : t;
}

}  // namespace sm

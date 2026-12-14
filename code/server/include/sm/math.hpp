// Small math of the controller: Eigen types and the quaternion operations of Isaac Lab 2.3.0
// (isaaclab/utils/math.py, read 2026-11-24 at github.com/isaac-sim/IsaacLab tag v2.3.0), which the simulated
// controller the policies were trained with used. Quaternions are (w, x, y, z), as there.
#pragma once

#include <Eigen/Dense>

namespace sm {

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat7 = Eigen::Matrix<double, 7, 7>;
using Mat67 = Eigen::Matrix<double, 6, 7>;
using Quat = Eigen::Vector4d;  // (w, x, y, z)

Quat quatMul(const Quat& a, const Quat& b);  // Hamilton product (quat_mul)
Quat quatConj(const Quat& q);                // quat_conjugate
Vec3 axisAngleFromQuat(Quat q);              // axis_angle_from_quat: w ≥ 0 first, Taylor below 1e-6 rad
Vec3 quatBoxMinus(const Quat& q1, const Quat& q2);  // quat_box_minus: log(q1 ⊗ q2*)
Quat quatFromRotvec(const Vec3& rv);  // the simulated controller's _rotvec_to_quat (quat_from_angle_axis, normalised)
Quat quatFromMatrix(const Mat3& R);   // unit, w ≥ 0
Mat3 matrixFromQuat(const Quat& q);

// The feedback cap (D18): per-block scaling of the feedback acceleration to the force / moment caps, a common
// factor to the hard bounds; the wrench is Λ times the scaled acceleration.
struct Caps {
  double f_cap, m_cap, f_bound, m_bound;
};
void capFeedback(const Mat6& lam, const Vec6& a, const Caps& c, Vec6* a_scaled, Vec6* wrench);
Vec6 boundWrench(const Vec6& w, double f_bound, double m_bound);
Vec6 carriedFeedback(const Mat6& lam, const Vec6& a, const Vec6& carry, const Caps& c);

// feedback_cap.blend / blend_step: the velocity-preserving acceleration blend between decisions.
struct Blend {
  double phi, v, p;  // blend_step: mean of φ over the step, velocity term, position term
};
void blendAt(double t, double tau, double T, double* phi, double* i1, double* i2);
Blend blendStep(double t, double h, double tau, double T);

// feedback_cap.limit_torque: clamp to ±tau_max, then move from tau_prev by at most step_max on the largest joint
// (one common factor). Returns the command; flags and the requested change via the pointers.
Vec7 limitTorque(const Vec7& tau, const Vec7& tau_prev, const Vec7& tau_max, double step_max, bool* clamped,
                 bool* limited, double* req);

}  // namespace sm

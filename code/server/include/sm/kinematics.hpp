// The FR3's kinematics as HERMES models them (hermes/robots/franka.py: modified DH, flange, hand yaw, TCP offset) —
// the TCP the synthesis and the policies use. The real robot's own model (libfranka) gives the same TCP when Desk's
// end effector is the Franka Hand preset; the server checks that at start (Kinematics::checkPose). The mock plant uses
// this FK and Jacobian.
#pragma once

#include <array>

#include "sm/math.hpp"

namespace sm {

struct Kinematics {
  std::array<std::array<double, 3>, 7> dh;  // (a, d, alpha) per joint, modified (Craig) convention
  double flange_d = 0.107, hand_yaw = -M_PI / 4, tcp_offset = 0.1034;

  /// TCP pose (4×4, base frame) and the geometric Jacobian (6×7, linear rows first) at joints q.
  void tcp(const Vec7& q, Mat4* T, Mat67* J) const;
};

}  // namespace sm

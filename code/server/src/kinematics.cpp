#include "sm/kinematics.hpp"

#include <cmath>

namespace sm {

void Kinematics::tcp(const Vec7& q, Mat4* T_out, Mat67* J_out) const {
  Mat4 T = Mat4::Identity();
  std::array<Mat4, 7> F;
  for (int k = 0; k < 7; ++k) {
    const double a = dh[k][0], d = dh[k][1], al = dh[k][2];
    const double ct = std::cos(q[k]), st = std::sin(q[k]), ca = std::cos(al), sa = std::sin(al);
    Mat4 D;
    D << ct, -st, 0.0, a, st * ca, ct * ca, -sa, -d * sa, st * sa, ct * sa, ca, d * ca, 0.0, 0.0, 0.0, 1.0;
    T = T * D;
    F[k] = T;
  }
  Mat4 hand = T;
  hand.block<3, 1>(0, 3) += T.block<3, 1>(0, 2) * flange_d;
  Mat4 Rz = Mat4::Identity();
  Rz(0, 0) = std::cos(hand_yaw);
  Rz(0, 1) = -std::sin(hand_yaw);
  Rz(1, 0) = std::sin(hand_yaw);
  Rz(1, 1) = std::cos(hand_yaw);
  hand = hand * Rz;
  Mat4 tcp = hand;
  tcp.block<3, 1>(0, 3) += hand.block<3, 1>(0, 2) * tcp_offset;
  if (T_out) *T_out = tcp;
  if (J_out) {
    const Vec3 p = tcp.block<3, 1>(0, 3);
    for (int k = 0; k < 7; ++k) {
      const Vec3 z = F[k].block<3, 1>(0, 2), o = F[k].block<3, 1>(0, 3);
      J_out->block<3, 1>(0, k) = z.cross(p - o);
      J_out->block<3, 1>(3, k) = z;
    }
  }
}

}  // namespace sm

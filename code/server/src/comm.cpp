#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "sm/backend.hpp"

namespace sm {
namespace {

sockaddr_in addr(const std::string& host, int port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) throw std::runtime_error("bad network.host " + host);
  return a;
}

template <size_t N>
bool finite(const double (&v)[N]) {
  for (size_t i = 0; i < N; ++i)
    if (!std::isfinite(v[i])) return false;
  return true;
}

}  // namespace

bool Comm::valid(const CommandPacket& p) const {
  if (p.magic != kCommandMagic || p.version != kProtocolVersion) return false;
  if (!finite(p.u) || !std::isfinite(p.grip) || std::abs(std::abs(p.grip) - 1.0) > 1e-9) return false;
  // a decision's input can exceed the input limit on a path (the path input plus the hold law): the controller clamps
  // it to ±input_limit, as the trained one did (process_actions); only absurd values are refused here
  for (int i = 0; i < 6; ++i)
    if (std::abs(p.u[i]) > 4.0 * c_.osc.input_limit[i]) return false;
  if (p.flags & kRefSet) {
    if (!finite(p.ref_pos) || !finite(p.ref_quat) || !finite(p.ref_v) || !finite(p.ref_w)) return false;
    const double n = std::sqrt(p.ref_quat[0] * p.ref_quat[0] + p.ref_quat[1] * p.ref_quat[1] +
                               p.ref_quat[2] * p.ref_quat[2] + p.ref_quat[3] * p.ref_quat[3]);
    if (std::abs(n - 1.0) > 1e-3) return false;
  }
  if (p.flags & kPostureSet) {
    if (!finite(p.posture)) return false;
    for (int i = 0; i < 7; ++i)
      if (p.posture[i] < c_.q_lim[i][0] || p.posture[i] > c_.q_lim[i][1]) return false;
  }
  return true;
}

bool Comm::valid(const JointCommandPacket& p) const {
  if (p.magic != kJointMagic || p.version != kProtocolVersion || p.kind > 2) return false;
  if (!std::isfinite(p.grip) || std::abs(std::abs(p.grip) - 1.0) > 1e-9) return false;
  if (p.kind == static_cast<uint16_t>(JointKind::Accel)) {
    if (!finite(p.u)) return false;
    for (int i = 0; i < 7; ++i)
      if (std::abs(p.u[i]) > c_.joint_accel_max) return false;
  }
  if (p.kind == static_cast<uint16_t>(JointKind::Path)) {
    if (p.n < 1 || p.n > static_cast<uint32_t>(kJointPathMax) || !std::isfinite(p.dt) || p.dt < 0.002 || p.dt > 0.5)
      return false;
    for (uint32_t k = 0; k < p.n; ++k)
      for (int i = 0; i < 7; ++i) {
        const double q = p.points[7 * k + i];  // inside the position guard's band, with room to stop
        if (!std::isfinite(q) || q < c_.q_lim[i][0] + c_.position_guard_margin + 0.02 ||
            q > c_.q_lim[i][1] - c_.position_guard_margin - 0.02)
          return false;
      }
  }
  return true;
}

void Comm::start() {
  tx_fd_ = socket(AF_INET, SOCK_DGRAM, 0);
  rx_fd_ = socket(AF_INET, SOCK_DGRAM, 0);
  if (tx_fd_ < 0 || rx_fd_ < 0) throw std::runtime_error("socket() failed");
  const sockaddr_in a = addr(c_.host, c_.command_port);
  if (bind(rx_fd_, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0)
    throw std::runtime_error("cannot bind the command port " + std::to_string(c_.command_port) + ": " +
                             std::strerror(errno));
  timeval tv{0, 100000};
  setsockopt(rx_fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  run_ = true;
  tx_ = std::thread(&Comm::sendLoop, this);
  rx_ = std::thread(&Comm::recvLoop, this);
}

void Comm::stop() {
  if (!run_.exchange(false)) return;
  if (tx_.joinable()) tx_.join();
  if (rx_.joinable()) rx_.join();
  close(tx_fd_);
  close(rx_fd_);
}

void Comm::sendLoop() {
  const sockaddr_in dst = addr(c_.host, c_.state_port);
  const sockaddr_in dst2 = addr(c_.host, c_.perception_port > 0 ? c_.perception_port : c_.state_port);
  uint64_t last = core_.state.version();
  while (run_) {
    const uint64_t v = core_.state.version();
    if (v != last) {
      last = v;
      const StatePacket s = core_.state.load();
      sendto(tx_fd_, &s, sizeof s, 0, reinterpret_cast<const sockaddr*>(&dst), sizeof dst);
      if (c_.perception_port > 0)  // the perception process (the wrist camera's pose, the held apple)
        sendto(tx_fd_, &s, sizeof s, 0, reinterpret_cast<const sockaddr*>(&dst2), sizeof dst2);
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
  }
}

void Comm::recvLoop() {
  alignas(8) unsigned char buf[2048];
  while (run_) {
    const ssize_t n = recv(rx_fd_, buf, sizeof buf, 0);
    if (n <= 0) continue;
    uint32_t magic;
    std::memcpy(&magic, buf, sizeof magic);
    if (magic == kCommandMagic && n == static_cast<ssize_t>(sizeof(CommandPacket))) {
      CommandPacket p;
      std::memcpy(&p, buf, sizeof p);
      if (!valid(p) || !core_.pushCommand(p)) core_.reject();
    } else if (magic == kJointMagic && n == static_cast<ssize_t>(sizeof(JointCommandPacket))) {
      JointCommandPacket p;
      std::memcpy(&p, buf, sizeof p);
      if (!valid(p) || !core_.pushJoint(p)) core_.reject();
    } else if (magic == kControlMagic && n == static_cast<ssize_t>(sizeof(ControlPacket))) {
      ControlPacket p;
      std::memcpy(&p, buf, sizeof p);
      if (p.version != kProtocolVersion || !core_.pushControl(p)) core_.reject();
    } else {
      core_.reject();
    }
  }
}

}  // namespace sm

#include <cmath>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <cstdio>
#include <cstring>

#include "sm/backend.hpp"

namespace sm {

void setupRealtimeThread(const Config& c) {
  if (c.lock_memory && mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
    std::fprintf(stderr, "[server] mlockall failed: %s (continuing)\n", std::strerror(errno));
  sched_param sp{};
  sp.sched_priority = c.rt_priority;
  const int rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
  if (rc != 0)
    std::fprintf(stderr, "[server] SCHED_FIFO %d not set: %s (continuing without RT priority)\n", c.rt_priority,
                 std::strerror(rc));
  if (c.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(c.cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }
  constexpr size_t kStack = 256 * 1024;  // prefault the stack pages once
  unsigned char buf[kStack];
  for (size_t i = 0; i < kStack; i += 4096) buf[i] = 0;
  asm volatile("" : : "r"(buf) : "memory");
}

MockPlant::MockPlant(const Config& c, const Vec7& q0) : kin(c.kin), q(q0), dq(Vec7::Zero()) {
  m_diag << 2.5, 2.5, 2.0, 2.0, 1.0, 0.8, 0.4;  // kg m²: a constant inertia (declared; not the FR3's)
}

TickIn MockPlant::input(double t) const {
  TickIn in;
  Mat4 T;
  Mat67 J;
  kin.tcp(q, &T, &J);
  in.O_T_EE = T;
  in.t = t;
  in.m.q = q;
  in.m.dq = dq;
  in.m.J = J;
  in.m.M = m_diag.asDiagonal();
  in.m.coriolis.setZero();
  in.m.pos = T.block<3, 1>(0, 3);
  in.m.quat = quatFromMatrix(T.block<3, 3>(0, 0));
  const Vec6 tw = J * dq;
  in.m.v = tw.head<3>();
  in.m.w = tw.tail<3>();
  return in;
}

void MockPlant::step(const Vec7& tau, double h) {
  last_tau = tau;
  Vec7 t = tau;
  for (int i = 0; i < 7; ++i) {
    if (friction[i] <= 0.0) continue;
    if (std::abs(dq[i]) < 1e-4 && std::abs(t[i]) <= friction[i]) {  // stuck
      t[i] = 0.0;
      dq[i] = 0.0;
    } else {
      const double s = std::abs(dq[i]) >= 1e-4 ? (dq[i] > 0 ? 1.0 : -1.0) : (t[i] > 0 ? 1.0 : -1.0);
      const double dq_new = dq[i] + (t[i] - s * friction[i]) / m_diag[i] * h;
      if (std::abs(dq[i]) >= 1e-4 && dq_new * dq[i] < 0.0) {  // friction stops it, does not reverse it
        dq[i] = 0.0;
        t[i] = 0.0;
        continue;
      }
      t[i] -= s * friction[i];
    }
  }
  dq += t.cwiseQuotient(m_diag) * h;
  q += dq * h;
}

int runMock(Core& core, const Config& c, const Vec7& q0) {
  setupRealtimeThread(c);
  MockPlant plant(c, q0);
  const double h = c.osc.h;
  core.begin(plant.input(0.0));
  timespec next;
  clock_gettime(CLOCK_MONOTONIC, &next);
  uint64_t k = 0;
  while (true) {
    TickIn in = plant.input(k * h);
    in.tau_J = plant.last_tau;
    const TickOut out = core.tick(in);
    if (out.finish) {
      std::fprintf(stderr, "[server] mock: the core ended control (fault)\n");
      return 2;
    }
    plant.step(out.tau, h);
    ++k;
    if (core.shutdown.load() && core.mode() == Mode::Hold) return 0;
    next.tv_nsec += static_cast<long>(h * 1e9);
    while (next.tv_nsec >= 1000000000L) {
      next.tv_nsec -= 1000000000L;
      ++next.tv_sec;
    }
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, nullptr);
  }
}

}  // namespace sm

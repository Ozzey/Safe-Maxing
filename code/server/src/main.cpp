// sm_franka_server — the FR3's 1 kHz torque server (HACS runs it with server/fr3_hacs.yaml: hacs real server).
//
//   sm_franka_server --config fr3_hacs.yaml --mock [--mock-q q1 … q7] [--mock-object-width W]
//   sm_franka_server --config fr3_hacs.yaml --check-connection [--robot-ip IP]     (read-only)
//   sm_franka_server --config fr3_hacs.yaml --real [--robot-ip IP]                 (MOTION: operator only)
//   sm_franka_server --print-protocol
//   diagnostics (any mode): --log FILE (1 kHz telemetry, saved at exit) --float (only Coriolis: no controller)
//                           --gain-scale S (stiffness × S², damping × S) --seconds N (stop after N s; Ctrl-C too)
//
// Starting --real starts the torque loop: the robot holds its current pose and then follows the decision side's
// commands. It is a motion command; only an operator at the enable / E-stop device runs it.
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <cstring>
#include <string>
#include <vector>

#include <memory>

#include "sm/backend.hpp"

using namespace sm;

static Core* g_core = nullptr;
extern "C" void onSignal(int) {
  if (g_core) g_core->shutdown.store(true);  // lock-free atomic store: async-signal-safe
}

static void printProtocol() {
  std::printf("{\"state\": %zu, \"command\": %zu, \"control\": %zu, \"joint\": %zu, \"version\": %u}\n",
              sizeof(StatePacket), sizeof(CommandPacket), sizeof(ControlPacket), sizeof(JointCommandPacket),
              kProtocolVersion);
}

int main(int argc, char** argv) {
  std::string config, ip, mode;
  Vec7 mock_q;
  mock_q << 0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785;  // the lab's home pose (HACS passes its own: --mock-q)
  double mock_object = 0.0, gain_scale = 1.0, seconds = 0.0;
  std::string log_path;
  bool float_mode = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--config" && i + 1 < argc) config = argv[++i];
    else if (a == "--robot-ip" && i + 1 < argc) ip = argv[++i];
    else if (a == "--mock" || a == "--real" || a == "--check-connection") mode = a;
    else if (a == "--mock-object-width" && i + 1 < argc) mock_object = std::atof(argv[++i]);
    else if (a == "--log" && i + 1 < argc) log_path = argv[++i];
    else if (a == "--gain-scale" && i + 1 < argc) gain_scale = std::atof(argv[++i]);
    else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
    else if (a == "--float") float_mode = true;
    else if (a == "--mock-q" && i + 7 < argc) {
      for (int j = 0; j < 7; ++j) mock_q[j] = std::atof(argv[++i]);
    } else if (a == "--print-protocol") {
      printProtocol();
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 1;
    }
  }
  if (config.empty() || mode.empty()) {
    std::fprintf(stderr, "usage: %s --config fr3.yaml (--mock | --check-connection | --real) [--robot-ip IP]\n",
                 argv[0]);
    return 1;
  }
  Config c;
  try {
    c = loadConfig(config);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "config: %s\n", e.what());
    return 1;
  }
  if (ip.empty()) ip = c.robot_ip;
  if (gain_scale <= 0.0 || gain_scale > 1.0) {
    std::fprintf(stderr, "--gain-scale must be in (0, 1]\n");
    return 1;
  }
  // softer controller for diagnostics: stiffness × s², damping × s (the damping ratio kept), the posture task too
  c.osc.kp *= gain_scale * gain_scale;
  c.osc.kd *= gain_scale;
  c.osc.kn *= gain_scale * gain_scale;
  c.osc.dn *= gain_scale;
  if (mode == "--check-connection") {
#ifdef SM_HAVE_LIBFRANKA
    return checkConnection(c, ip);
#else
    std::fprintf(stderr, "built without libfranka\n");
    return 1;
#endif
  }
  Core core(c);
  core.float_mode = float_mode;
  std::unique_ptr<Telemetry> tel;
  if (!log_path.empty()) {
    tel = std::make_unique<Telemetry>(static_cast<size_t>(180.0 / c.osc.h));  // the last 3 min of ticks (≈ 270 MB)
    core.telemetry = tel.get();
    core.franka_log_path = log_path + ".franka.csv";
  }
  g_core = &core;
  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);
  std::thread timer;
  if (seconds > 0.0) {
    timer = std::thread([&core, seconds] {
      const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
      while (std::chrono::steady_clock::now() < end && !core.shutdown.load())
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      core.shutdown.store(true);
    });
  }
  // the log writer: an episode's telemetry (ControlOp::SaveLog) to <the --log file's folder>/telemetry_<id>.bin, off the
  // real-time thread (HACS's real runs keep each episode's 1 kHz record)
  std::atomic<bool> writer_stop{false};
  std::thread writer;
  if (tel) {
    const size_t slash = log_path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? std::string(".") : log_path.substr(0, slash);
    writer = std::thread([&core, &tel, &writer_stop, dir] {
      LogRequest r;
      while (!writer_stop.load()) {
        while (core.popLogRequest(&r)) {
          const std::string path = dir + "/telemetry_" + std::to_string(r.id) + ".bin";
          bool complete = false;
          size_t written = 0;
          const bool ok = tel->saveTicks(path, r.first, r.last, &complete, &written);
          std::fprintf(stderr, "[server] telemetry ticks %llu-%llu: %zu rows -> %s%s%s\n", (unsigned long long)r.first,
                       (unsigned long long)r.last, written, path.c_str(), complete ? "" : " (its start was overwritten)",
                       ok ? "" : " (NOT saved)");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
  }
  Comm comm(core, c);
  try {
    comm.start();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "network: %s\n", e.what());
    return 1;
  }
  if (float_mode || gain_scale != 1.0 || seconds > 0.0)
    std::fprintf(stderr, "[server] diagnostics: float %s, gain scale %.3f, stop after %.1f s, log %s\n",
                 float_mode ? "ON (only Coriolis, no controller)" : "off", gain_scale, seconds,
                 log_path.empty() ? "-" : log_path.c_str());
  std::fprintf(stderr, "[server] %s: decisions %.0f Hz (budget %.1f ms), servo %.0f Hz; state -> %s:%d, commands <- %d\n",
               mode.c_str(), 1.0 / c.osc.T, 1e3 * c.budget_s, 1.0 / c.osc.h, c.host.c_str(), c.state_port,
               c.command_port);
  int rc = 0;
  if (mode == "--mock") {
    GripperWorker gripper(core, c, makeMockGripper(c.hand_max_width, mock_object));
    gripper.start();
    rc = runMock(core, c, mock_q);
    gripper.stop();
  } else {
#ifdef SM_HAVE_LIBFRANKA
    GripperWorker* g = nullptr;
    rc = runReal(core, c, ip, &g);
    if (g) g->stop();
#else
    std::fprintf(stderr, "built without libfranka: --real unavailable\n");
    rc = 1;
#endif
  }
  comm.stop();
  core.shutdown.store(true);
  if (timer.joinable()) timer.join();
  writer_stop.store(true);
  if (writer.joinable()) writer.join();
  if (tel && tel->n.load() > 0) {  // the last 60 s at exit, float32 (each episode's own record: SaveLog; the whole
                                   // 3-minute ring as float64 was 211 MB per server run, 2026-12-13)
    const size_t total = tel->n.load(), i = total - 1;
    const uint64_t last = static_cast<uint64_t>(tel->buf[(i % tel->rows) * Telemetry::kCols + Telemetry::kCols - 1]);
    const uint64_t span = static_cast<uint64_t>(60.0 / c.osc.h);
    bool complete = false;
    size_t written = 0;
    const bool ok = tel->saveTicks(log_path, last > span ? last - span : 0, last, &complete, &written);
    std::fprintf(stderr, "[server] telemetry: the last %zu ticks -> %s %s\n", written, log_path.c_str(), ok ? "" : "(NOT saved)");
  }
  return rc;
}

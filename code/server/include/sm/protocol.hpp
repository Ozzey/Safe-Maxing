// Decision side ↔ server packets: localhost UDP, little-endian, packed, fixed layout. hacs/real/torque_server.py
// mirrors them (struct formats); `sm_franka_server --print-protocol` prints the sizes and the test compares.
//
//   server → decision side (network.state_port): StatePacket, one per decision period (in an episode: the snapshot the
//                                                decision with that seq must be computed on)
//   decision side → server (network.command_port): CommandPacket (an episode's decision), JointCommandPacket (a joint
//                                                  episode's decision: HACS on the real FR3) or ControlPacket
#pragma once

#include <cstdint>

namespace sm {

constexpr uint32_t kStateMagic = 0x54534D53;    // "SMST"
constexpr uint32_t kCommandMagic = 0x4D434D53;  // "SMCM"
constexpr uint32_t kControlMagic = 0x54434D53;  // "SMCT"
constexpr uint32_t kJointMagic = 0x434A4D53;    // "SMJC"
constexpr uint16_t kProtocolVersion = 3;        // 2: the joint episode (Mode::Joint, JointCommandPacket, q_ref / dq_ref);
                                                // 3: anchored paths, SaveLog (2026-12-13)
constexpr int kJointPathMax = 16;               // a joint path decision's points at most

// Joint episode (HACS on the real FR3, hacs/real/torque_server.py): a continuous joint reference q_r under
// the decisions, realised by the joint impedance law τ = K (q_r − q) + D (q̇_r − q̇) + M q̈_r + c (the goto move's
// gains) every tick. A decision is one of
//   Accel  q̈_r = u (7, rad/s²) held until the next decision (HERMES's joint-space controller: the detour handed over
//          to it); flags bit 0: the reference restarts from the measured state when the decision is applied; bit 1
//          (staged): the reference goes on as it is for the rest of this period and u starts exactly at the next
//          period's first tick (the reference state there is the snapshot's integrated over one period, known in
//          advance: HERMES decides on it and its input is held from exactly that state, as in its game)
//   Path   q_r through `n` joint positions at the snapshot's time + (i+1) dt (a cubic: from the reference where the
//          decision is applied, Catmull-Rom tangents, at rest at the last point; held there after it). flags bit 0
//          (anchored, 2026-12-13): points[0] is the path at the snapshot's time itself and the knots are points[1 …] at
//          i dt; every knot's tangent is the central difference of the path's own points, (p[i+1] − p[i−1]) / 2 dt, so
//          a path resent every period gives each knot the same tangent each time and the reference stays on one C1
//          curve (Catmull-Rom from the reference re-bent it at every period: the arm shook)
//   Brake  the reference brought to rest along its direction at joint.brake_acc, then held
// A decision not there within the budget: Brake for it (a Path goes on: it reaches ahead and ends at rest; counted
// either way; max_consecutive_misses → protective stop). The
// reference's speed is kept within controller.joint_tracking dq_max; |q_r − q| above joint.track_max → protective stop.
enum class JointKind : uint16_t { Accel = 0, Path = 1, Brake = 2 };

enum class Mode : uint16_t { Idle = 0, Hold = 1, Episode = 2, Stopping = 3, Moving = 4, Fault = 5, Joint = 6 };
enum class FaultCode : uint8_t {
  None = 0,
  JointVelocity = 1,  // a joint reached velocity_guard_ratio of its limit
  JointPosition = 2,  // a joint came within position_guard_margin of a hard limit
  Deadline = 3,       // max_consecutive_misses decisions in a row missed the budget
  NonFinite = 4,      // a measured value or the command torque was not finite (control ended)
  RobotError = 5,     // libfranka reported an error (reflex, abort): the operator recovers
  BadCommand = 6,     // a command failed validation (rejected; the episode stops)
  Tracking = 7        // joint episode: the joints more than joint.track_max from the reference
};
enum class ControlOp : uint16_t {
  Ping = 1,          // reply with a state packet
  StartEpisode = 2,  // from Hold: posture = the episode's null-space posture; decisions start at seq 0
  Stop = 3,          // protective stop: brake to rest, then hold
  Hold = 4,          // from Hold: re-anchor the hold at the measured pose
  Goto = 5,          // from Hold: joint move to q_target (≥ duration s) — a motion command, operator only
  ClearFault = 6,    // the operator acknowledges a fault (after Stop/at rest): back to Hold
  Grip = 7,          // from Hold: the gripper to posture[0] > 0 ? open : closed (an episode's start state)
  Shutdown = 8,
  StartJoint = 9,    // from Hold: a joint episode (the reference at the measured joints, at rest); decisions from seq 0
  SaveLog = 10       // any mode, with --log: the telemetry of servo ticks posture[0] … posture[1] (a state packet's tick)
                     // to <the --log file's folder>/telemetry_<posture[2]>.bin (+ .json), float32, by a non-real-time
                     // thread (an episode's record; the ring keeps the last 3 minutes)
};

#pragma pack(push, 1)
struct StatePacket {
  uint32_t magic;
  uint16_t version;
  uint16_t mode;     // Mode
  uint64_t seq;      // the episode's decision index of this snapshot; outside an episode the period count
  uint64_t tick;     // servo ticks since the control loop started
  double t;          // s since the control loop started
  double q[7], dq[7];
  double O_T_EE[16];  // TCP pose, column-major (libfranka's O_T_EE; the mock: HERMES's FK)
  double ref_pos[3], ref_quat[4], ref_v[3], ref_w[3];  // the controller's reference at the snapshot (w x y z)
  double posture[7];
  double width;       // m: the Hand's opening
  double f_ext[6];    // O_F_ext_hat_K (N, N m)
  double tau_cmd[7];  // the last commanded torque (N m)
  double jv_ratio_max;  // max over the period of max_j |q̇_j| / limit_j
  double grip_target;   // +1 open / −1 closed
  uint8_t persist, gripper_busy, gripper_ok, fault;  // fault: FaultCode
  uint32_t deadline_misses, stale_commands, rejected_commands, torque_sat_ticks, rate_limited_ticks;
  uint32_t last_latency_ticks;  // ticks from the previous snapshot to its decision's application (budget+1: missed)
  double q_ref[7], dq_ref[7];   // joint episode: the joint reference at the snapshot (else the measured joints, 0)
};

struct CommandPacket {
  uint32_t magic;
  uint16_t version;
  uint16_t flags;  // bit 0 ref_set, bit 1 posture_set, bit 2 persist
  uint64_t seq;    // the snapshot this decision was computed on
  double u[6];     // virtual acceleration (a, α), base frame, m/s², rad/s²
  double grip;     // +1 open / −1 closed
  double ref_pos[3], ref_quat[4], ref_v[3], ref_w[3];  // the placement (ref_set): its value at the snapshot's time
  double posture[7];
};

struct JointCommandPacket {
  uint32_t magic;
  uint16_t version;
  uint16_t kind;   // JointKind
  uint64_t seq;    // the snapshot this decision was computed on
  uint32_t flags;  // Accel: bit 0 restart from the measured state, bit 1 staged (from the next period's start);
                   // Path: bit 0 anchored (points[0] at the snapshot's time: the tangents' anchor)
  uint32_t n;      // Path: points (1 … kJointPathMax)
  double grip;     // +1 open / −1 closed
  double u[7];     // Accel: rad/s²
  double dt;       // Path: s between points
  double points[kJointPathMax * 7];  // Path: rad, point i at the snapshot's time + (i+1) dt
};

struct ControlPacket {
  uint32_t magic;
  uint16_t version;
  uint16_t op;  // ControlOp
  double posture[7];
  double q_target[7];
  double duration;
};
#pragma pack(pop)

constexpr uint16_t kRefSet = 1, kPostureSet = 2, kPersist = 4;

}  // namespace sm

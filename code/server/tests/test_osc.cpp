// The controller's pieces against golden values (tests/golden.yaml, frozen: computed once from the simulated
// controller's reference code, which is not part of this code): the feedback cap, the blend, the torque limit,
// Isaac Lab's quaternion error, HERMES's FK / Jacobian, the FR3 velocity limits and a decision sequence of the
// transcribed VirtualAccelOSCAction.
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "sm/config.hpp"
#include "sm/kinematics.hpp"
#include "sm/osc.hpp"

using namespace sm;

static int failures = 0;

static std::vector<double> V(const YAML::Node& n) {
  std::vector<double> v;
  for (const auto& x : n) v.push_back(x.as<double>());
  return v;
}

template <typename A, typename B>
static void near(const char* what, const A& got, const B& want, double tol) {
  double err = 0;
  for (int i = 0; i < static_cast<int>(want.size()); ++i) err = std::max(err, std::abs(got[i] - want[i]));
  if (!(err <= tol)) {
    std::printf("FAIL %s: max error %.3e > %.1e\n", what, err, tol);
    ++failures;
  }
}

static Measured measured(const Kinematics& kin, const Vec7& q, const Vec7& dq, const Mat7& M, const Vec7& cor) {
  Measured m;
  Mat4 T;
  kin.tcp(q, &T, &m.J);
  m.q = q;
  m.dq = dq;
  m.M = M;
  m.coriolis = cor;
  m.pos = T.block<3, 1>(0, 3);
  m.quat = quatFromMatrix(T.block<3, 3>(0, 0));
  const Vec6 tw = m.J * dq;
  m.v = tw.head<3>();
  m.w = tw.tail<3>();
  return m;
}

int main() {
  const YAML::Node g = YAML::LoadFile(SM_GOLDEN);
  const Config cfg = loadConfig(SM_SPEC);
  const Caps caps{15.0, 3.0, 20.0, 3.5};
  for (const auto& c : g["cap"]) {
    const auto l = V(c["lam"]);
    const Mat6 lam = Eigen::Map<const Mat6>(l.data());
    const auto av = V(c["a"]), cv = V(c["carry"]);
    const Vec6 a = Eigen::Map<const Vec6>(av.data()), carry = Eigen::Map<const Vec6>(cv.data());
    Vec6 as, w;
    capFeedback(lam, a, caps, &as, &w);
    near("cap a_scaled", as, V(c["a_scaled"]), 1e-10);
    near("cap wrench", w, V(c["wrench"]), 1e-10);
    near("carried", carriedFeedback(lam, a, carry, caps), V(c["carried"]), 1e-10);
  }
  for (const auto& b : g["blend"]) {
    const Blend s = blendStep(b["t"].as<double>(), b["h"].as<double>(), b["tau"].as<double>(), b["T"].as<double>());
    near("blend_step", std::vector<double>{s.phi, s.v, s.p}, V(b["step"]), 1e-12);
  }
  const Vec7 tmax = (Vec7() << 87, 87, 87, 87, 12, 12, 12).finished();
  for (const auto& l : g["limit"]) {
    const auto t = V(l["tau"]), p = V(l["prev"]);
    bool cl, li;
    double req;
    const Vec7 out = limitTorque(Eigen::Map<const Vec7>(t.data()), Eigen::Map<const Vec7>(p.data()), tmax, 0.95, &cl,
                                 &li, &req);
    near("limit_torque", out, V(l["out"]), 1e-12);
    if (cl != l["clamped"].as<bool>() || li != l["limited"].as<bool>() || std::abs(req - l["req"].as<double>()) > 1e-12) {
      std::printf("FAIL limit_torque flags\n");
      ++failures;
    }
  }
  for (const auto& q : g["quat"]) {
    const auto a = V(q["q1"]), b = V(q["q2"]), rv = V(q["rv"]);
    near("quat_box_minus", quatBoxMinus(Quat(a.data()), Quat(b.data())), V(q["box_minus"]), 1e-9);
    near("rotvec_to_quat", quatFromRotvec(Vec3(rv.data())), V(q["from_rotvec"]), 1e-12);
  }
  for (const auto& f : g["fk"]) {
    const auto q = V(f["q"]);
    Mat4 T;
    Mat67 J;
    cfg.kin.tcp(Eigen::Map<const Vec7>(q.data()), &T, &J);
    near("fk T", Eigen::Map<const Eigen::Matrix<double, 16, 1>>(T.data()), V(f["T"]), 1e-12);
    near("fk J", Eigen::Map<const Eigen::Matrix<double, 42, 1>>(J.data()), V(f["J"]), 1e-12);
  }
  for (const auto& v : g["velocity"]) {
    const auto q = V(v["q"]), dq = V(v["dq"]);
    const double r = velocityRatio(cfg, Eigen::Map<const Vec7>(q.data()), Eigen::Map<const Vec7>(dq.data()));
    near("velocity ratio", std::vector<double>{r}, std::vector<double>{v["ratio"].as<double>()}, 1e-9);
  }
  // the decision sequence
  const YAML::Node o = g["osc"], pp = o["params"];
  OscParams p;
  p.kp = Vec6::Constant(400.0);
  p.kd = 2.0 * p.kp.cwiseSqrt();
  p.kn = pp["kn"].as<double>();
  p.dn = pp["dn"].as<double>();
  p.caps = caps;
  p.ramp = pp["ramp"].as<double>();
  p.T = pp["T"].as<double>();
  p.h = pp["h"].as<double>();
  p.restart_carry = pp["restart_carry"].as<bool>();
  const auto il = V(pp["input_limit"]), post = V(pp["posture"]);
  p.input_limit = Eigen::Map<const Vec6>(il.data());
  p.tau_max = tmax;
  p.torque_rate = pp["torque_rate"].as<double>();
  Osc osc(p);
  osc.setPosture(Eigen::Map<const Vec7>(post.data()));
  const auto Mv = V(o["M"]), cv = V(o["coriolis"]);
  const Mat7 M = Eigen::Map<const Mat7>(Mv.data());
  const Vec7 cor = Eigen::Map<const Vec7>(cv.data());
  int k = 0;
  for (const auto& d : o["seq"]) {
    const auto q0 = V(d["ticks"][0]["q"]), qd0 = V(d["ticks"][0]["qd"]);
    const Measured s0 = measured(cfg.kin, Eigen::Map<const Vec7>(q0.data()), Eigen::Map<const Vec7>(qd0.data()), M, cor);
    const bool persist = d["persist"].as<bool>();
    osc.setPersist(persist);
    if (persist) {
      const auto pos = V(d["placed"]["pos"]), v = V(d["placed"]["v"]), qu = V(d["placed"]["quat"]),
                 w = V(d["placed"]["w"]);
      osc.setReference({Vec3(pos.data()), Vec3(v.data()), Vec3(w.data()), Quat(qu.data())});
    }
    const auto u = V(d["u"]);
    osc.startDecision(Eigen::Map<const Vec6>(u.data()), s0, 0.0);
    for (const auto& t : d["ticks"]) {
      const auto q = V(t["q"]), qd = V(t["qd"]);
      const Measured s = measured(cfg.kin, Eigen::Map<const Vec7>(q.data()), Eigen::Map<const Vec7>(qd.data()), M, cor);
      const Vec7 tau = osc.tick(s);
      char what[64];
      std::snprintf(what, sizeof what, "osc tau (decision %d)", k);
      near(what, tau, V(t["tau"]), 1e-8);
      near("osc reference", osc.refState().pos, V(t["ref"]), 1e-12);
    }
    ++k;
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "all golden checks passed", failures);
  return failures ? 1 : 0;
}

"""Tier-3 tasks: decoupled double integrators (feedback-linearised robots) with lazy boxes and moving obstacles.

A task file (``tasks/*.json``) gives the axes (kind, workspace interval), the kinds (grid, input lattice, period and
the declared acceleration-disturbance bound ``d_max`` — formal tubes via ``AxisKind.from_acceleration_bound``), the
coarse cell and box size, the start, the target box, the obstacles (closed boxes in position space) and the obstacle
moves (``{"at": decision, "i": obstacle, "lo": [...], "hi": [...]}``).

Protocol per run: plan from the start (time to the first certified action), then drive the robot with inputs from the
progress set ``A_prog(x)`` (random proposals projected) under disturbances at their declared bounds; at each move's
decision, ``BoxWorld.move_obstacle`` from the robot's current state (update latency) and ``certify``. Reported: times,
memory of the abstraction, certificate after every update, violations (a decision point in an obstacle), domain
exits (a state outside every winning set: a model-mismatch event), arrival.

hermes-task --task examples/decoupled/tasks/<name>.json [--runs 5] [--no-certify] [--out f]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import hermes
from hermes.axis import AxisKind
from hermes.generator import Generator
from hermes.world import BoxWorld


def memory_bytes(gen: Generator) -> int:
    """Bytes of the abstraction: rank maps of every option, safe / invariant / target sets of every node, ports."""
    seen, total = set(), 0

    def add(t):
        nonlocal total
        if isinstance(t, torch.Tensor) and id(t) not in seen:
            seen.add(id(t))
            total += t.numel() * t.element_size()

    for maps in gen.rank.values():
        for t in maps:
            add(t)
    for n in gen.nodes.values():
        for t in list(n.S) + list(n.W) + list(n.T or []):
            add(t)
    for e in gen.edges.values():
        for t in list(e.port_src) + list(e.port_dst):
            add(t)
    return total


def make(task: dict) -> tuple[Generator, BoxWorld, dict]:
    kinds = {name: AxisKind.from_acceleration_bound(**k) for name, k in task["kinds"].items()}
    gen = Generator(kinds)
    axes = task["axes"]
    world = BoxWorld(gen, [a["kind"] for a in axes], [a["lo"] for a in axes], [a["hi"] for a in axes],
                     cell=task["cell"], obstacles=[tuple(o) for o in task["obstacles"]],
                     target=tuple(task["target"]), box_max=task.get("box_max", 8))  # fmt: skip
    return gen, world, kinds


def run_once(task: dict, seed: int, certify_every: bool = True) -> dict:
    gen, world, kinds = make(task)
    D = len(task["axes"])
    p = np.asarray(task["start"], dtype=np.float64)
    v = np.zeros(D)
    t0 = time.perf_counter()
    first = world.plan(p, v)
    t_first = time.perf_counter() - t0
    out = {"seed": seed, "t_first_s": round(t_first, 5), "first": {k: first[k] for k in ("winning", "boxes")
                                                                     if k in first},
           "memory_first_B": memory_bytes(gen)}  # fmt: skip
    if certify_every:
        out["certify_first"] = gen.certify()
    if not first["winning"]:
        out.update(arrived=False, reason="start not winning")
        return out
    kind_of = [kinds[a["kind"]] for a in task["axes"]]
    wp_ = torch.tensor([k.w_p for k in kind_of], dtype=torch.float64)
    wv_ = torch.tensor([k.w_v for k in kind_of], dtype=torch.float64)
    dt = kind_of[0].dt
    g = torch.Generator().manual_seed(seed)
    st = {"p": torch.tensor(p[None]), "v": torch.tensor(v[None])}
    node = torch.tensor([first["node"]])
    moves = sorted(task.get("moves", []), key=lambda m: m["at"])
    lat, certs, violations, exits, arrived, decisions = [], [], 0, 0, False, 0
    tgt_lo, tgt_hi = (torch.tensor(x, dtype=torch.float64) for x in task["target"])
    proj_ms = []
    for t in range(task.get("max_decisions", 2000)):
        while moves and moves[0]["at"] == t:
            m = moves.pop(0)
            r = world.move_obstacle(m["i"], m["lo"], m["hi"], st["p"][0].numpy(), st["v"][0].numpy())
            lat.append({"at": t, "s": round(r["s"], 5), "winning": r["winning"], "dropped": r["dropped"],
                        "added": r["boxes_added"]})  # fmt: skip
            if certify_every:
                certs.append(gen.certify())
            if not r["winning"]:
                out.update(arrived=False, reason=f"not winning after move at {t}", updates=lat, certify=certs)
                return out
            node = torch.tensor([r["node"]])
        t1 = time.perf_counter()
        res = gen.project(st, node, 2 * torch.rand(1, D, dtype=torch.float64, generator=g) - 1,
                          progress=torch.ones(1, dtype=torch.bool))  # fmt: skip
        proj_ms.append(1e3 * (time.perf_counter() - t1))
        exits += int((~res["ok"]).sum())
        node, u = res["node"], res["u"]
        s1 = torch.randint(0, 2, (1, D), generator=g).double() * 2 - 1  # disturbances at the declared bounds
        s2 = torch.randint(0, 2, (1, D), generator=g).double() * 2 - 1
        st = {"p": st["p"] + st["v"] * dt + 0.5 * u * dt * dt + s1 * wp_, "v": st["v"] + u * dt + s2 * wv_}
        decisions += 1
        for ol, oh in world.obs:
            if bool(((st["p"][0].numpy() >= ol) & (st["p"][0].numpy() <= oh)).all()):
                violations += 1
        if bool(((st["p"][0] >= tgt_lo) & (st["p"][0] <= tgt_hi)).all()) and not moves:
            arrived = True
            break
    out.update(arrived=arrived, decisions=decisions, violations=violations, domain_exits=exits, updates=lat,
               update_s_median=float(np.median([u["s"] for u in lat])) if lat else None,
               project_ms_median=round(float(np.median(proj_ms)), 3), memory_end_B=memory_bytes(gen),
               boxes_end=len(world.boxes))  # fmt: skip
    if certify_every:
        out["certify"] = certs
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="hermes-task", description="A decoupled-axes task: lazy boxes, obstacle moves, closed loop, certificate."
    )
    ap.add_argument("--task", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--no-certify", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    task = json.load(open(args.task))
    runs = [run_once(task, s, not args.no_certify) for s in range(args.runs)]
    out = {"task": task["name"], "code": hermes.provenance(), "runs": runs,
           "arrived": sum(r.get("arrived", False) for r in runs),
           "violations": sum(r.get("violations", 0) for r in runs),
           "t_first_s_median": float(np.median([r["t_first_s"] for r in runs]))}  # fmt: skip
    print(json.dumps(out, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

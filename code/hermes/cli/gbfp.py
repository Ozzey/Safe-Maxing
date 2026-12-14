"""Any pFaces gb_fp configuration on HERMES's general backend: the same ``.cfg`` that drives pFaces drives this script
(grids, period, dynamics, growth bound, target / obstacles / safe set), the dynamics translated by
``hermes.pfaces.expr`` with the kernel's float32 semantics. Spec: ``target`` → reach-avoid, ``safe`` → invariance.

With ``--raw <dump>`` the result is compared to pFaces's dump of the same configuration (winning domain cell for
cell; admissible and controller pairs on non-avoid cells). ``--pfaces-mode --fma`` reproduces pFaces exactly: its
non-sticky iteration and its fused-multiply-add float32 rounding (measured 2026-10-26: 0 differing pairs on vehicle,
vehicle_x10, truck1); the defaults are the standard least fixpoint and per-operation rounding (the torch reference).
Timings are the last of ``--repeat`` builds (warm
kernels); the first build includes Warp's compilation.

hermes-gbfp --cfg <file.cfg> [--raw <file.raw>] [--backend warp|torch] [--pfaces-mode] [--fma] [--device cuda]
          [--frontier auto|gather|scatter|none] [--repeat 2] [--certify 2000] [--out run.json]
hermes-gbfp --light --cfg <file.cfg> ...   (``hermes.cli.gbfp_light``: posts recomputed, for grids too large to store)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

import hermes
from hermes.grid import RANK_INF, Grid, System, abstract, certify, invariant, reach
from hermes.pfaces import cfg as pcfg
from hermes.pfaces import expr
from hermes.pfaces import raw as praw


def build(prob: pcfg.GbfpProblem, device: str, backend: str, sticky: bool, frontier) -> dict:
    grid, ugrid = Grid(prob.ss_lb, prob.ss_ub, prob.ss_eta), Grid(prob.is_lb, prob.is_ub, prob.is_eta)
    spec = "reach" if prob.targets else "safe"
    if not prob.targets and not prob.safes:
        raise SystemExit("the configuration has neither a target nor a safe set")
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)
    if backend == "warp":
        from hermes.grid_warp import abstract_warp, invariant_warp, reach_warp

        post_w, growth_w, _ = expr.warp_functions(prob.post, prob.growth, prob.D, prob.M, prob.pre)
        t0 = time.perf_counter()
        ab = abstract_warp(grid, ugrid, post_w, growth_w, prob.tau, prob.ss_err, post_ode=prob.post_ode,
                           growth_ode=prob.growth_ode, device=device)  # fmt: skip
    else:
        post_t, growth_t = expr.torch_functions(prob.post, prob.growth, prob.D, prob.M, prob.pre)
        sys = System(post_t, growth_t, prob.tau, post_ode=prob.post_ode, growth_ode=prob.growth_ode)
        t0 = time.perf_counter()
        ab = abstract(grid, ugrid, sys, prob.ss_err, device=device)
    sync()
    t1 = time.perf_counter()
    if backend == "warp" and os.environ.get("HERMES_WARP_FMA", "0") == "1":
        from hermes.grid_warp import centres as centres_fma

        x = centres_fma(grid, device)  # set membership from the same fused arithmetic as the posts
    else:
        x = grid.centres(device)
    avoid = grid.member(x, prob.avoids)
    out = {"grid": grid, "ab": ab, "avoid": avoid, "spec": spec, "abstract_s": round(t1 - t0, 4)}
    if spec == "reach":
        target = grid.member(x, prob.targets)
        res = (reach_warp(ab, target, avoid, sticky=sticky, frontier=frontier) if backend == "warp"
               else reach(ab, target, avoid, sticky=sticky))  # fmt: skip
        sync()
        out.update(target=target, res=res, iterations=res.iterations, winning=res.winning, inside=res.inside)
    else:
        safe = grid.member(x, prob.safes)
        if backend == "warp":
            Z, adm, it = invariant_warp(ab, safe, avoid, frontier=frontier)
        else:
            Z, adm, it = invariant(ab, safe, avoid)
        sync()
        out.update(safe=safe, winning=Z, admissible=adm, inside=adm, iterations=it)
    out["fixpoint_s"] = round(time.perf_counter() - t1, 4)
    return out


def compare(b: dict, dump: praw.RawDump) -> dict:
    dev = b["ab"].device
    win_p = torch.from_numpy(dump.winning).to(dev)
    avoid_p = torch.from_numpy(dump.avoid).to(dev)
    keep = ~b["avoid"]
    adm_p = torch.from_numpy(dump.all_posts_in).to(dev) & keep[:, None]
    adm_r = (b["res"].admissible if b["spec"] == "reach" else b["admissible"]) & keep[:, None]
    out = {"cells": int(win_p.numel()), "pairs": int(adm_p.numel()),
           "winning_pfaces": int(win_p.sum()), "winning_hermes": int(b["winning"].sum()),
           "winning_differ": int((win_p != b["winning"]).sum()), "avoid_differ": int((avoid_p != b["avoid"]).sum()),
           "admissible_pairs_pfaces_nonavoid": int(adm_p.sum()), "admissible_pairs_hermes": int(adm_r.sum()),
           "admissible_differ_nonavoid": int((adm_p != adm_r).sum())}  # fmt: skip
    if b["spec"] == "reach":
        ctl_p = torch.from_numpy(dump.controller).to(dev) & keep[:, None]
        out["controller_pairs_pfaces_nonavoid"] = int(ctl_p.sum())
        out["controller_differ_nonavoid"] = int((ctl_p != (b["res"].entry & keep[:, None])).sum())
    g = b["grid"]
    steps = torch.tensor(g.steps, device=dev)
    zero = torch.zeros_like(steps)
    ab = b["ab"]
    differ = 0
    for u in range(ab.U):  # per input: the dump stays on the host, one (X, D) slice at a time on the device
        plo = g.to_index(torch.from_numpy(dump.lo[:, u].copy()).to(dev)).clamp(min=zero, max=steps - 1)
        phi = g.to_index(torch.from_numpy(dump.hi[:, u].copy()).to(dev)).clamp(min=zero, max=steps - 1)
        differ += int((((plo != ab.lo[:, u]) | (phi != ab.hi[:, u])).any(-1) & ab.valid[:, u]).sum())
    out["rect_differ_valid_pairs"] = differ
    return out


def main(argv: list[str] | None = None) -> None:
    import sys  # noqa: PLC0415

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--light" in argv:
        from . import gbfp_light  # noqa: PLC0415

        argv.remove("--light")
        return gbfp_light.main(argv)
    ap = argparse.ArgumentParser(
        prog="hermes-gbfp", description="A pFaces gb_fp configuration on HERMES's grid backend."
    )
    ap.add_argument("--light", action="store_true", help="posts recomputed every iteration (hermes.grid_light)")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--backend", default="warp", choices=["torch", "warp"])
    ap.add_argument("--pfaces-mode", action="store_true", help="pFaces's non-sticky reach iteration")
    ap.add_argument("--frontier", default="auto", choices=["auto", "gather", "scatter", "none"])
    ap.add_argument(
        "--fma",
        action="store_true",
        help="warp: fused multiply-adds as pFaces's OpenCL build "
        "(HERMES_WARP_FMA=1): post corners then equal pFaces's bit for bit; off = the torch reference's rounding",
    )
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--certify", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.fma:
        os.environ["HERMES_WARP_FMA"] = "1"  # read when hermes.grid_warp is first imported (in build)
    prob = pcfg.problem(pcfg.load(args.cfg))
    for _ in range(args.repeat):
        b = build(
            prob, args.device, args.backend, not args.pfaces_mode, args.frontier if args.frontier != "none" else False
        )
    g = b["grid"]
    out = {"example": prob.name, "cfg": args.cfg, "spec": b["spec"], "backend": args.backend,
           "mode": "pfaces" if args.pfaces_mode else "standard", "frontier": args.frontier,
           "fma": bool(args.fma),
           "device": args.device, "code": hermes.provenance(), "steps": g.steps, "cells": g.n, "inputs": b["ab"].U,
           "abstract_s": b["abstract_s"], "fixpoint_s": b["fixpoint_s"], "iterations": b["iterations"],
           "winning": int(b["winning"].sum()), "avoid": int(b["avoid"].sum()),
           "memory_posts_MB": round(2 * b["ab"].lo.numel() * 4 / 1e6, 1)}  # fmt: skip
    if b["spec"] == "reach":
        r = b["res"].rank
        out["rank_max"] = int(r[r < RANK_INF].max()) if bool(b["winning"].any()) else None
    if args.certify:
        gen = torch.Generator().manual_seed(0)
        pairs = torch.stack([torch.randint(0, b["ab"].X, (args.certify,), generator=gen),
                             torch.randint(0, b["ab"].U, (args.certify,), generator=gen)], 1)  # fmt: skip
        out["certify"] = certify(b["ab"], b["winning"], b["inside"], pairs)
    if args.raw:
        out["pfaces"] = compare(b, praw.load(args.raw))
    print(json.dumps(out, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

"""A pFaces gb_fp configuration on HERMES's general backend **without stored posts** (``hermes.grid_light``): for grids
a stored abstraction cannot hold — pFaces's truck3 (1.7·10⁹ cells), truck4 (1.84·10⁹) and lander (5.45·10⁹), where
pFaces 1.4 fails to allocate 271, 375 and 995 GB on a 16 GB GPU. Reach specs (``target``) only.

Reported: time, iterations, set memory, winning cells, and the sampled independent certificate
(``hermes.grid.certify_sampled``: soundness and, in the standard iteration, maximality at random cells, rectangles
recomputed with the torch reference). The certificate uses per-operation rounding, so run without ``--fma`` when it
must pass bit-exactly (``--fma`` reproduces pFaces's fused multiply-adds; ulp-level differences at cell boundaries can
then show up as certificate disagreements, which the record reports as such).

hermes-gbfp --light --cfg <cfg> [--pfaces-mode] [--fma] [--no-ranks] [--samples 2000] [--repeat 1] [--out f]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

import hermes
from hermes.grid import Grid, System, certify_sampled
from hermes.pfaces import cfg as pcfg
from hermes.pfaces import expr


def winning_cells(bits: torch.Tensor, limit: int, chunk: int = 1 << 24) -> torch.Tensor | None:
    """Flat indices of the set's cells (None if more than ``limit``): nonzero words found in chunks, then expanded."""
    shifts = torch.arange(32, device=bits.device, dtype=torch.int64)
    out, total = [], 0
    for i in range(0, bits.numel(), chunk):
        w = bits[i : i + chunk]
        nz = w.nonzero().flatten()
        if nz.numel() == 0:
            continue
        words = w[nz].to(torch.int64) & 0xFFFFFFFF
        hit = ((words[:, None] >> shifts) & 1).bool()
        cells = ((nz + i).to(torch.int64)[:, None] * 32 + shifts)[hit]
        total += cells.numel()
        if total > limit:
            return None
        out.append(cells)
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.int64, device=bits.device)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="hermes-gbfp --light", description="A pFaces gb_fp configuration without stored posts (hermes.grid_light)."
    )
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--pfaces-mode", action="store_true")
    ap.add_argument("--fma", action="store_true")
    ap.add_argument("--no-ranks", action="store_true", help="skip the int16 rank map (2 bytes per cell)")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.fma:
        os.environ["HERMES_WARP_FMA"] = "1"
    from hermes.grid_light import popcount, reach_light  # noqa: PLC0415 - after HERMES_WARP_FMA is set

    prob = pcfg.problem(pcfg.load(args.cfg))
    if not prob.targets:
        raise SystemExit("run_light: reach specs only (the configuration has no target)")
    grid, ugrid = Grid(prob.ss_lb, prob.ss_ub, prob.ss_eta), Grid(prob.is_lb, prob.is_ub, prob.is_eta)
    pw, gw, _ = expr.warp_functions(prob.post, prob.growth, prob.D, prob.M, prob.pre)
    ranks = not args.no_ranks and grid.n * 2 < 6e9
    for _ in range(args.repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = reach_light(grid, ugrid, pw, gw, prob.tau, prob.targets, prob.avoids, prob.ss_err,
                          post_ode=prob.post_ode, growth_ode=prob.growth_ode, sticky=not args.pfaces_mode,
                          ranks=ranks)  # fmt: skip
        torch.cuda.synchronize()
        t = time.perf_counter() - t0
    bits = res["bits"]
    out = {"example": prob.name, "cfg": args.cfg, "backend": "hermes.grid_light", "code": hermes.provenance(),
           "mode": "pfaces" if args.pfaces_mode else "standard", "fma": args.fma, "cells": grid.n, "inputs": ugrid.n,
           "steps": grid.steps, "time_s": round(t, 3), "iterations": res["iterations"],
           "winning": popcount(bits), "memory_sets_MB": round(res["memory_B"] / 1e6, 1),
           "ranks": ranks, "gpu_peak_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1)}  # fmt: skip
    if args.samples:
        post_t, growth_t = expr.torch_functions(prob.post, prob.growth, prob.D, prob.M, prob.pre)
        sys_t = System(post_t, growth_t, prob.tau, post_ode=prob.post_ode, growth_ode=prob.growth_ode)
        lb = torch.tensor(grid.lb, dtype=torch.float32)
        eta = torch.tensor(grid.eta, dtype=torch.float32)

        def winning(cells):
            c = cells.to(bits.device)
            w = bits[(c // 32)].to(torch.int64) & 0xFFFFFFFF
            return ((w >> (c % 32)) & 1).bool().cpu()

        def centre(cells):
            return lb + grid.indices(cells).to(torch.float32) * eta

        t1 = time.perf_counter()
        tgt = lambda c: grid.member(centre(c), prob.targets)  # noqa: E731
        avd = lambda c: grid.member(centre(c), prob.avoids)  # noqa: E731
        out["certify"] = certify_sampled(grid, ugrid, sys_t, winning, tgt, avd, prob.ss_err, samples=args.samples,
                                         sticky=not args.pfaces_mode)  # fmt: skip
        # soundness on the winning set itself (a small set is missed by uniform samples)
        win_cells = winning_cells(bits, limit=10_000_000)
        if win_cells is not None and win_cells.numel():
            g = torch.Generator().manual_seed(1)
            pick = win_cells[torch.randperm(win_cells.numel(), generator=g)[: args.samples]]
            out["certify_winning"] = certify_sampled(grid, ugrid, sys_t, winning, tgt, avd, prob.ss_err,
                                                     sticky=not args.pfaces_mode, cells=pick.cpu())  # fmt: skip
        out["certify_s"] = round(time.perf_counter() - t1, 1)
    print(json.dumps(out, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

"""Readers for the pFaces ``gb_fp`` file formats, so the same problem files drive pFaces and HERMES.

``cfg``: the configuration-file parser and the gb_fp problem (grids, period, dynamics, sets). ``cprog`` / ``expr``:
the OpenCL-C dynamics and growth-bound code translated into PyTorch (``hermes.grid``) and Warp (``hermes.grid_warp``)
functions with C's float / double promotion. ``raw``: pFaces's ``.raw`` controller dump (optional; for comparisons).
"""

"""Tsit5 cache and predictor regressions; requires a CUDA device."""
import re

import numpy as np

from mumaxplus import Ferromagnet, Grid, World


def make_solver(demag=False):
    world = World(cellsize=(5e-9, 5e-9, 5e-9))
    magnet = Ferromagnet(world, Grid((8, 6, 4)))
    magnet.msat = 800e3
    magnet.aex = 13e-12
    magnet.alpha = 0.02
    magnet.enable_demag = demag
    magnet.magnetization = (1, 0.2, 0.1)
    world.bias_magnetic_field = (0, 0, 0.1)
    solver = world.timesolver
    solver.adaptive_timestep = False
    solver.timestep = 1e-14
    solver.set_method("Tsit5")
    return world, magnet, solver


def reused(capfd):
    return [int(n) for n in re.findall(r"fsal-reused=(\d+)", capfd.readouterr().err)]


def test_tsit5_fsal_and_invalidation(monkeypatch, capfd):
    monkeypatch.setenv("MUMAXPLUS_PROFILE_STEPS", "1")
    monkeypatch.delenv("MUMAXPLUS_EXTRAPOLATE_DEMAG", raising=False)
    world, magnet, solver = make_solver()
    _, reference, control = make_solver()
    solver.steps(4)
    assert reused(capfd) == [0, 1, 1, 1]
    control.steps(4)
    capfd.readouterr()
    np.testing.assert_allclose(magnet.magnetization.eval(), reference.magnetization.eval(), atol=1e-7, rtol=0)

    changes = [
        lambda w, m, s: setattr(m, "magnetization", (0.8, 0.3, 0.2)),
        lambda w, m, s: setattr(m, "alpha", 0.1),
        lambda w, m, s: setattr(w, "bias_magnetic_field", (0.01, 0.02, 0.1)),
        lambda w, m, s: s.invalidate_demag_history(),
        lambda w, m, s: setattr(s, "time", 1e-12),
    ]
    for change in changes:
        change(world, magnet, solver)
        change(reference.world, reference, control)
        control.set_method("Tsit5")  # Fresh stepper supplies an uncached control.
        solver.steps(1)
        assert reused(capfd) == [0]
        control.steps(1)
        capfd.readouterr()
        np.testing.assert_allclose(magnet.magnetization.eval(), reference.magnetization.eval(), atol=1e-7, rtol=0)


def test_tsit5_prediction_keeps_separate_check(monkeypatch, capfd):
    monkeypatch.setenv("MUMAXPLUS_PROFILE_STEPS", "1")
    monkeypatch.delenv("MUMAXPLUS_DEMAG_SUBSPACE", raising=False)
    _, magnet, solver = make_solver(demag=True)
    _, reference, control = make_solver(demag=True)
    solver.configure_demag_extrapolation(True)
    control.configure_demag_extrapolation(False)
    solver.steps(12)
    assert reused(capfd) == [0]*12
    assert solver.demag_stats["predicted"] > 0
    assert solver.demag_stats["checks"] > 0
    control.steps(12)
    np.testing.assert_allclose(magnet.magnetization.eval(), reference.magnetization.eval(), atol=3e-6, rtol=0)

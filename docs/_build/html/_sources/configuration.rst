Configuration
=============

Set environment variables before starting Python. This avoids changing settings
partway through an existing world or predictor. Use ``0`` and ``1`` for boolean
switches; the accepted values below describe the current implementation.

Execution and precision
-----------------------

``--multigpu``
    Enable MPI sessions before constructing a world. Launch one process per
    GPU with ``mpirun``. There is no equivalent environment switch.
    See :doc:`running` for rank mapping and collective-call requirements.

``MUMAXPLUS_FP_PRECISION``
    Select the module at import. Default: ``SINGLE``. Accepts ``SINGLE``, ``1``,
    ``32``, or ``DOUBLE``, ``2``, ``64``. The command-line option
    ``--mumaxplus-fp-precision`` accepts the same values and takes precedence.
    The requested module must already be built; see :doc:`install`.

``MUMAXPLUS_PRUNE_DEMAG``
    Default: enabled. Only ``0`` disables it. Read when the FFT executor is
    initialized. Avoids transforming padded zeros on eligible multi-GPU 3D
    layouts. Eligibility requires evenly divisible physical z slabs and padded
    y slabs, matching system and magnet grids, and a doubled FFT grid in each
    direction. Other layouts use the general FFT path.

``MUMAXPLUS_LOCAL_RK``
    Default: enabled. Only ``0`` disables it. Checked when selecting local RK
    execution. On supported two-GPU simulations, keeps field assembly, torque
    and RK work local and gathers magnetization between stages. Supports
    deterministic ordinary ferromagnets and coordinated adaptive decisions.
    Thermal, sublattice, custom-equation and coupled elastic cases fall back
    to replicated execution. This switch does not enable demag prediction.

Demag prediction
----------------

Exact demag is the default. The solver API is the preferred way to configure
prediction:

.. code-block:: python

   solver.configure_demag_extrapolation(
       True, atol=1e-6, rtol=1e-4, checked=True
   )
   print(solver.demag_extrapolation)
   print(solver.demag_stats)

An explicit call overrides environment settings for that solver. Without one,
the solver reads the following settings when advancing. Algorithm-specific
settings are retained by the predictor, so start a new world when changing the
experimental predictor selection. Use identical settings on all MPI ranks.

``MUMAXPLUS_EXTRAPOLATE_DEMAG``
    Default: off. Only ``1`` enables prediction. Supported cases and fallback
    behavior are described in :doc:`running`.

``MUMAXPLUS_DEMAG_CHECK``
    Default: on. Only ``0`` disables the polynomial endpoint check. Unchecked
    prediction is intended for comparisons and development.

``MUMAXPLUS_DEMAG_ATOL``
    Absolute field tolerance in tesla. Default: ``1e-6`` for the polynomial,
    ``1e-8`` for source-space prediction.

``MUMAXPLUS_DEMAG_RTOL``
    Relative field tolerance. Default: ``1e-4`` for the polynomial, ``1e-6``
    for source-space prediction.

Tolerances must be finite and nonnegative. Polynomial checks compare the maximum
cell field error to ``atol + rtol * max_cell |B_exact|``. MPI ranks agree on the
check decision; the smallest requested tolerances are used, and checking is
kept on if any rank requests it. These are field tolerances, not bounds on
accumulated trajectory error.

Experimental predictors
-----------------------

These options are off by default and are not part of the recommended quick
start or the public timing figures.

``MUMAXPLUS_DEMAG_NEAR``
    Only ``1`` enables a 3×3×3 nearby-cell correction instead of the self-cell
    correction. The API equivalent is ``near=True``. Only the remaining field
    is extrapolated. It can reduce prediction error, but the stencil adds work
    at every stage. It is not supported by the source-space predictor.

``MUMAXPLUS_DEMAG_SUBSPACE``
    Only ``1`` selects source-space prediction instead of the time polynomial;
    prediction must also be enabled. Read when creating the predictor.
    Fits the current magnetization to stored patterns and bounds the residual
    contribution before skipping a solve. Supports one or two GPUs within the
    fixed-step prediction scope. It has not outperformed the polynomial in
    the measured workloads.

``MUMAXPLUS_SUBSPACE_RESPONSE_MARGIN``
    Assumed maximum stored-response error in tesla. Default: ``1e-7`` in SINGLE,
    ``1e-12`` in DOUBLE. Must be finite and nonnegative. Read when creating the
    source-space predictor. The allowance is propagated through basis updates;
    it is not a rigorous floating-point FFT error bound.

``MUMAXPLUS_SUBSPACE_AUDIT``
    Default: off. Use ``1`` to solve would-be skipped source-space stages
    exactly and check their errors against the bound and tolerance. Use ``0``
    to disable. Read when creating the predictor. An audit failure uses the
    exact field and resets the basis. Audited runs do not measure acceleration.

Diagnostics
-----------

``MUMAXPLUS_PROFILE_STEPS``
    Default: off. A nonempty value other than ``0`` enables per-step and demag
    checkpoints. Read at each step. Profiling adds synchronization, so turn it
    off for performance measurements. Inclusive timings contain their nested
    categories; do not sum them twice.

``GPU_ABORT``
    By default, a CUDA error prints a message and exits. The exact value
    ``OFF`` allows execution to continue after printing the error. Checked
    when handling an error. This is a debugging aid; subsequent results may
    be invalid.

Library and build environment
-----------------------------

``CUDA_VISIBLE_DEVICES`` controls which GPUs CUDA exposes and their order.
Every MPI rank must see the same list. ``NVSHMEM_SYMMETRIC_SIZE`` sets the
NVSHMEM heap size; choose it for the grid and available GPU memory.
Both are library settings, rather than multimaxplus solver options.

``CUFFTMP_ROOT`` and ``NVSHMEM_ROOT`` locate libraries during CMake
configuration. The finder also accepts ``CUFFTMP_HOME`` and ``NVSHMEM_HOME``
in the environment. ``PATH`` and ``LD_LIBRARY_PATH`` must select matching SDK
binaries and shared libraries at runtime. ``PYTHONPATH`` selects the Python
source and compiled module. The ``SDK`` and ``MULTIMAX_ROOT`` variables used
in :doc:`install` are shell shortcuts.

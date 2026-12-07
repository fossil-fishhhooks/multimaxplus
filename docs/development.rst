Development and testing
=======================

Tests
-----

With a configured build and SDK environment:

.. code-block:: bash

   python -m pip install pytest pandas
   python -m pytest -m "not slow and not mumax3"

Tests marked ``mumax3`` require an external mumax³ installation. Tests marked
``slow`` can be run separately. GPU tests require a working CUDA device.

Two-GPU local RK checks:

.. code-block:: bash

   mpirun --bind-to none -n 2 python benchmarks/local_rk_smoke.py \
       --multigpu --build-dir build-double

Prediction checks and accuracy gates:

.. code-block:: bash

   BUILD_DIR=build-double bash benchmarks/check_demag_control.sh /path/to/check-results
   DOUBLE_BUILD_DIR=build-double SINGLE_BUILD_DIR=build-single \
       bash benchmarks/validate_demag.sh /path/to/validation /path/to/sp4-initial.npy

Read ``benchmarks/DEMAG_EXTRAPOLATION.md`` for required build directories,
precision selection, snapshot comparisons and source-space audits.
The suites contain problem-specific accuracy gates; they are not universal
error guarantees.

Profiling and benchmarks
-------------------------

``MUMAXPLUS_PROFILE_STEPS=1`` enables timing checkpoints. They synchronize GPU
work and affect execution time. Disable them for timing comparisons.
``benchmarks/benchmark_suite.py`` collects exact execution data, and
``benchmarks/benchmark_extrapolation.py`` compares prediction modes. Launch
these controllers directly with Python; they launch MPI workers themselves.
Use ``--help`` for grids, build directories and precision settings.

Retain the CSVs, settings, logs and initial-state identity with each run. Keep
accuracy comparisons separate from timed intervals. Public plots are generated
with:

.. code-block:: bash

   python docs/diagrams/plots/make_plots.py /path/to/collected-data

Building the documentation
--------------------------

The documentation uses Sphinx and NumPy-style docstrings. From an environment
where the compiled package imports successfully:

.. code-block:: bash

   python -m pip install sphinx sphinxcontrib-video sphinx-copybutton \
       sphinx-design sphinx-book-theme sphinxcontrib-plantuml
   cd docs
   make html

Open ``_build/html/index.html``. Class diagram generation additionally needs
``clang-uml``, Clang and PlantUML; it is skipped when ``clang-uml`` is absent.
Generated HTML belongs in ``docs/_build`` and should not be committed.

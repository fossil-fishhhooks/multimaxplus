Installation
============

Multimaxplus is built from source on Linux. CUDA, cuFFTMp, NVSHMEM and
CUDA-aware MPI are required, including for single-GPU execution.
The upstream mumax⁺ wheels do not include this fork.

Requirements
------------

* A CUDA-capable NVIDIA GPU and a driver compatible with the chosen CUDA version.
* Python 3.11 or newer, CMake 3.24 or newer, Ninja and a C++17 host compiler.
* Matching cuFFTMp, NVSHMEM and CUDA-aware MPI libraries.

The commands below use the tested Ubuntu 24.04, Python 3.12 and NVIDIA HPC SDK
26.5 / CUDA 13.2 setup. Two-GPU tests used A100 SXM4 80 GB GPUs with NVLink.
Other installations may need different package names and library paths.

Install dependencies
--------------------

On Ubuntu 24.04:

.. code-block:: bash

   sudo apt update
   sudo apt install build-essential gfortran pkg-config git ca-certificates \
       python3.12 python3.12-dev python3.12-venv \
       libnuma1 libnl-3-200 libnl-route-3-200 libibverbs1 ibverbs-providers

Install `NVIDIA HPC SDK <https://developer.nvidia.com/hpc-sdk>`_, including
its CUDA, math and communication libraries. Follow NVIDIA's installation
instructions to choose the installation directory. The example below assumes
``/opt/nvidia/hpc_sdk/Linux_x86_64/26.5``.

.. code-block:: bash

   git clone --recursive https://github.com/fossil-fishhhooks/multimaxplus.git
   cd multimaxplus
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip setuptools wheel 'cmake>=3.24' ninja
   python -m pip install 'numpy>=2' scipy matplotlib 'pyovf>=0.2.15' tqdm

Set the environment
-------------------

Run this in the repository directory, adjusting ``SDK`` for your installation.
Use the same SDK's compiler, MPI and runtime libraries for building and running.

.. code-block:: bash

   export SDK=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5
   export NVSHMEM_ROOT="$SDK/comm_libs/13.2/nvshmem"
   export PATH="$SDK/comm_libs/mpi/bin:$SDK/cuda/13.2/bin:$SDK/compilers/bin:$PATH"
   export LD_LIBRARY_PATH="$NVSHMEM_ROOT/lib:$SDK/math_libs/13.2/lib64:$SDK/math_libs/13.2/lib64/cufftmp:$SDK/cuda/13.2/lib64:$SDK/comm_libs/mpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   export MULTIMAX_ROOT="$PWD"
   command -v nvcc mpicxx mpirun
   nvidia-smi

Restore this environment and activate the virtual environment in each new shell.
The SDK's MPI path can differ between installations; use its supplied environment
script if ``comm_libs/mpi`` is not present.

Build
-----

This builds both precisions into separate directories:

.. code-block:: bash

   for precision in SINGLE DOUBLE; do
       suffix=$(echo "$precision" | tr '[:upper:]' '[:lower:]')
       cmake -S . -B "build-$suffix" -G Ninja \
           -DCMAKE_BUILD_TYPE=Release \
           -DCMAKE_CUDA_ARCHITECTURES=native \
           -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
           -DCMAKE_CUDA_COMPILER="$SDK/cuda/13.2/bin/nvcc" \
           -DCUDAToolkit_ROOT="$SDK/cuda/13.2" \
           -DMPI_CXX_COMPILER="$SDK/comm_libs/mpi/bin/mpicxx" \
           -DCUFFTMP_ROOT="$SDK/math_libs/13.2" \
           -DNVSHMEM_ROOT="$NVSHMEM_ROOT" \
           -DPYBIND11_FINDPYTHON=ON \
           -DPython_EXECUTABLE="$(command -v python)" \
           -DFP_PRECISION="$precision" \
           -DMUMAX_MODULE_NAME="_mumaxpluscpp_$suffix"
       cmake --build "build-$suffix" --target "_mumaxpluscpp_$suffix" --parallel 64
   done

To build just one precision, use only ``SINGLE`` or ``DOUBLE`` in the loop.
For an A100 build without a GPU present, replace ``native`` with ``80``.

Select the build to run:

.. code-block:: bash

   export MUMAXPLUS_FP_PRECISION=DOUBLE
   export PYTHONPATH="$MULTIMAX_ROOT/build-double/src/bindings:$MULTIMAX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'import mumaxplus; from mumaxplus import _cpp; print(mumaxplus.FP_PRECISION, _cpp.__file__)'

For single precision, use ``SINGLE`` and ``build-single``. The reported module
must come from the selected build directory. Changing the runtime setting does
not build a missing module.

First run
---------

Save the example in :doc:`running` as ``simulation.py``, then run:

.. code-block:: bash

   python simulation.py
   mpirun --bind-to none -n 2 python simulation.py --multigpu

The second command requires two visible GPUs. MPI installations normally refuse
to run as root; use an ordinary user, or the launcher's root option when required
by a container environment.

Troubleshooting
---------------

* **Wrong module or precision:** check ``PYTHONPATH``, the selected build
  directory and ``MUMAXPLUS_FP_PRECISION``.
* **Missing MPI or shared libraries:** restore the SDK environment. Check that
  ``mpirun`` and ``mpicxx`` belong to the same installation used by CMake.
* **Old paths in a build:** use a fresh build directory after moving the SDK,
  changing compilers or replacing the operating-system environment.
* **NVSHMEM allocation failure:** inspect GPU memory use and the
  ``NVSHMEM_SYMMETRIC_SIZE`` setting. Its required size depends on the grid.

See :doc:`configuration` for runtime controls and :doc:`development` for tests.

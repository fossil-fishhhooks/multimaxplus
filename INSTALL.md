# Installing multimaxplus

Multimaxplus is built from source on Linux. It needs a CUDA-capable NVIDIA GPU, cuFFTMp, NVSHMEM and CUDA-aware MPI. These libraries are required even when running on one GPU.

The tested setup uses Ubuntu 24.04, Python 3.12, NVIDIA HPC SDK 26.5 with CUDA 13.2, and two A100 SXM4 80 GB GPUs connected by NVLink.

Follow the [installation guide](docs/install.rst) for dependencies, environment setup, single- and double-precision builds, and a first run. The guide uses NVIDIA HPC SDK to provide the CUDA and communication libraries together.

The precision selected at runtime must have been built. Setting `MUMAXPLUS_FP_PRECISION=DOUBLE` does not compile a double-precision module.

After installation, see:

- [Running simulations](docs/running.rst) for one- and two-GPU examples.
- [Configuration](docs/configuration.rst) for solver settings and environment variables.

The upstream mumax⁺ wheels and Colab environment do not include this fork's multi-GPU implementation.

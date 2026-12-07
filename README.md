<!-- markdownlint-disable MD028 MD033 MD034 -->
# multimaxplus

Multimaxplus is a fork of [mumax⁺](https://github.com/mumax/plus), a GPU-accelerated micromagnetic simulator with a Python interface. It adds multi-GPU demagnetizing-field calculations and time-solver optimizations. The Python package is still called `mumaxplus`.

Single-GPU execution is the default. Multi-GPU execution currently targets one Linux server; testing has used two NVIDIA A100 SXM GPUs connected by NVLink. Large 3D simulations benefit most. Small grids and thin films can be faster on one GPU.

## Installation

Build from source using [INSTALL.md](INSTALL.md). The fork requires CUDA, cuFFTMp, NVSHMEM and CUDA-aware MPI, including for single-GPU execution. Upstream mumax⁺ wheels do not contain these changes.

## Running simulations

Run a Python script on one GPU:

```bash
python simulation.py
```

Run it on two GPUs:

```bash
mpirun --bind-to none -n 2 python simulation.py --multigpu
```

Exact demag is the default. Checked polynomial prediction is an optional acceleration for supported fixed-step simulations. See the [running guide](docs/running.rst) for examples, restrictions and MPI usage.

## Performance

![Full dynamics timings](docs/diagrams/plots/01_timestep_time.png)

Full dynamics on a 512×512×32 grid, in double precision, using two A100 SXM4 80 GB GPUs. The one-GPU baseline is this fork with exact demag. Checked prediction uses a field approximation; see [performance and validation](docs/validation.rst) for settings and accuracy results.

## Documentation

- [Installation](docs/install.rst)
- [Running simulations](docs/running.rst)
- [Configuration reference](docs/configuration.rst)
- [Performance and validation](docs/validation.rst)
- [Development and testing](docs/development.rst)

The existing API reference, tutorials and examples are in `docs/` and `examples/`. The [upstream documentation](https://mumax.github.io/plus/) describes the shared mumax⁺ API. Please report fork-specific issues in [this repository](https://github.com/fossil-fishhhooks/multimaxplus/issues).

## mumax⁺

mumax⁺ is developed by the DyNaMat group at Ghent University. Please cite its paper when using the simulator:

> mumax+: extensible GPU-accelerated micromagnetics and beyond
>
> https://www.nature.com/articles/s41524-025-01893-y

## Contributing

Contributions are welcome. Fork the repository and open a pull request.

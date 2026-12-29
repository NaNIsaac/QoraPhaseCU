# QoraPhaseCU

[![Tests](https://github.com/NaNIsaac/QoraPhaseCU/actions/workflows/ci.yml/badge.svg)](https://github.com/NaNIsaac/QoraPhaseCU/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/NaNIsaac/QoraPhaseCU/blob/main/LICENSE)

A diffraction detector records intensity but not the wave's phase. To
estimate the object that produced the pattern, phase-retrieval algorithms
repeatedly compare an object guess with the measured intensity and apply
constraints to that guess.

**QoraPhaseCU implements those algorithms in C++20 and CUDA**, alongside a
CPU reference implementation. It follows the reconstruction steps of
[QoraPhase](https://github.com/NaNIsaac/QoraPhase), the JAX version, so that
the same kinds of reconstruction can be tested on different backends. The
Python interface also exposes `qpc.reconstruct(...)`.

This repository also documents an **optimization experiment**, not just a
finished GPU library. It keeps versions ranging from a straightforward port
to batched and graph-launched kernels, half-precision storage, and cuFFT
callbacks, with their measured trade-offs in
[the optimization log](docs/OPTIMIZATION.md). ER, HIO, RAAR, shrinkwrap and
detwinning are the reconstruction steps described later in this README.

![Simulated object, its diffraction intensity, and the reconstruction](https://raw.githubusercontent.com/NaNIsaac/QoraPhaseCU/main/docs/reconstruction.png)

**Figure:** a known, simulated 64×64 object produces a noiseless diffraction
pattern. The CUDA reconstruction starts from eight random guesses and shows
the best resulting object. Its recorded Fourier error is 2.5e-7, and its
relative error against the known object is 7.2e-7. No object support was
supplied; the code derived and updated one during reconstruction.
[Figure script](examples/readme_figure.py). This is a **synthetic test**, not
validation of an unknown experimental sample.

## Reconstruction example and performance tests

- **Reconstruction example:** [figure](docs/reconstruction.png) · [generation script](examples/readme_figure.py) — synthetic intensity and the recovered complex object.
- **Benchmarked optimization work:** [CUDA optimization log](docs/OPTIMIZATION.md) — benchmarked variants and recorded trade-offs; inspect the stated hardware and conditions before comparing numbers.
- **Validation and limitations:** [development/testing instructions](#development) · [known scope](#what-this-does-not-do).
- **Reference implementation:** [QoraPhase](https://github.com/NaNIsaac/QoraPhase) for the corresponding JAX algorithms.

## Quick start

Requires CMake 3.28+, Ninja (the presets use it), a C++20 compiler (MSVC or gcc),
and for the GPU backend the CUDA Toolkit 12.8 or newer.

```bash
cmake --preset cuda-release        # or cpu-release without CUDA
cmake --build --preset cuda-release
ctest --preset cuda-release
```

```cpp
#include <qoraphasecu/qoraphasecu.hpp>

const auto problem = qpcu::make_problem(intensity, {256, 256});  // support derived
const auto runs = qpcu::reconstruct(problem, qpcu::default_recipe(),
                                    {.backend = qpcu::Backend::cuda, .starts = 8});
const auto& best = runs[qpcu::best_index(runs)];                 // best.object, best.errors
```

`examples/reconstruct.cpp` is the same in full. Link with
`target_link_libraries(app PRIVATE qoraphasecu::qoraphasecu)` after
`add_subdirectory`.

Python (numpy in, numpy out), built from a clone:

```bash
pip install .                                               # CPU only
pip install . -C cmake.define.QORAPHASECU_CUDA=ON           # with the CUDA backend
```

`.github/workflows/wheels.yml` builds CPU-only wheels with cibuildwheel (one
abi3 wheel for CPython 3.12 and later per platform) for Linux x86_64
(manylinux_2_28, libgomp bundled), Windows AMD64 (vcomp140 bundled) and macOS
arm64, and runs the Python tests against each. The macOS wheel is built without
OpenMP: Apple Clang has none, and Homebrew's libomp would raise the wheel's
minimum macOS to the runner's (26). Only the CPU reference's element-wise loops
are single-threaded there; pocketfft still uses its own threads. There are no
CUDA wheels: they would have to ship or find cuFFT (and, for the callback
variant, nvJitLink and NVRTC) at run time, so the CUDA backend is built from
source as above.

```python
import numpy as np
import qoraphasecu as qpc

intensity = np.load("pattern.npy")  # centred 2D or 3D diffraction intensity
result = qpc.reconstruct(intensity)  # pass support=... if you have one
result.amplitude, result.phase, result.errors
```

`backend="auto"` (the default) uses CUDA when a device is present.

## Documentation

[The QoraPhaseCU page on the documentation hub](https://nanisaac.github.io/docs/qoraphasecu/) is built from this
repository's `docs/`, and the same pages read on GitHub:

- [Overview](docs/index.md) — what the repository contains and how to read it
- [Architecture](docs/ARCHITECTURE.md) — the C++ and CUDA layout and the Python bindings
- [Optimization log](docs/OPTIMIZATION.md) — every variant with its measured trade-off
- [Paper draft](docs/PAPER.md)

How to build each part and run its tests: [Development](#development).

## Array conventions

The same as QoraPhase:

| | |
|---|---|
| **Origin** | Every public array is **center-origin**: index `n / 2` is q=0. The FFT order is internal. |
| **`intensity`** | A measured **intensity**, not an amplitude. Internally `sqrt(max(intensity, 0))`. |
| **`mask`** | `1` / `True` marks an **unusable** pixel. Masked pixels are left unconstrained, never forced to zero. |
| **`support`** | `1` / `True` is inside the object. Omit it and an autocorrelation support is derived. |

## Composing a reconstruction

Code order is execution order, and the first argument of an algorithm is its
iteration count.

```cpp
const auto r = qpcu::recipe(
    qpcu::repeat(10, qpcu::RAAR{50, 0.9f}, qpcu::Shrinkwrap{}),
    qpcu::ER{200});
```

```python
recipe = qpc.Recipe(
    qpc.repeat(10, qpc.RAAR(50, beta=0.9), qpc.Shrinkwrap()),
    qpc.ER(200),
)
ensemble = qpc.reconstruct(intensity, recipe=recipe, starts=32, batch=4)
best = ensemble.best
```

`default_recipe()` is QoraPhase's: RAAR(50), detwin(HIO(20)), RAAR(50),
repeat(8, RAAR(50), Shrinkwrap()), ER(200). Shrinkwrap defaults to threshold 0.3
and sigma 1.0 relative to the maximum (`Threshold::rms` is the other option);
QoraPhase's README explains why those are the first numbers to re-tune on real
data.

A reconstruction is determined only up to a global phase, a translation and a
conjugate flip. `qpcu::aligned_error(a, reference, shape)` (Python:
`qpc.aligned_error`) compares two objects after removing all three, to whole
pixels.

## With QoraPhase

A QoraPhase recipe built from the stages listed below runs here unchanged, and
the results go back into QoraPhase. Tested against the PyPI release `qoraphase==0.1.0`
(`uv pip install --group qoraphase`):

```python
import qoraphase as qp
import qoraphasecu as qpc

recipe = qp.Recipe(qp.RAAR(200), qp.detwin(qp.HIO(20)), qp.ER(100))
ensemble = qpc.reconstruct(intensity, support=support, recipe=recipe, starts=8)

qpc.from_qoraphase(recipe)  # the equivalent qpc.Recipe
ensemble.best.to_qoraphase()  # a qp.Reconstruction
ensemble.to_qoraphase(qp.CDI(intensity, support=support)).average()  # qp.Ensemble
```

Two operations have no QoraPhase stage: `qpc.window(*stages, width=0.7)` runs stages against
the measured amplitude times a Gaussian whose standard deviation is `width` times the extent of
each axis, for low-to-high resolution schedules, and `qpc.detwin(..., cut="quadrant")` keeps a
quadrant of the array instead of half the support. Tests compare both with the CPU backend in
every fp32 variant; the fp16 variants (`half`, `mixed`) are not compared for them.

`ER`, `HIO`, `RAAR`, `Shrinkwrap`, `Recipe`, `repeat` and `detwin` convert with
their parameters. Any other stage, including a subclass of one of these (its
`step` may differ), raises `TypeError` naming it. The plain arrays already follow
QoraPhase's conventions: `object` is center-origin complex64, `support` is bool,
and `errors` (QoraPhase: `metrics`) is the same normalized Fourier error per
iteration. The random starts are drawn differently, so the same `seed` does not
give the same runs; `python/tests/test_qoraphase.py` therefore checks that both
libraries reach a Fourier error below 1e-3 and that their best objects agree to
1e-2 after alignment.

`examples/qoraphase_gpu.py` runs `qp.default_recipe()` (720 iterations) with 4
starts and the known support through both, best of 3 after a warm-up. QoraPhase
runs on JAX's CPU backend (JAX has no CUDA build for Windows); Ryzen 5 7500F,
RTX 5070:

| size | QoraPhase JAX CPU | QoraPhaseCU CUDA | speed-up | Fourier error JAX / CUDA | CUDA vs JAX object |
|---|---:|---:|---:|---:|---:|
| 256^2 | 0.58 s | 0.020 s | 29x | 1.6e-7 / 2.4e-7 | 6.0e-7 |
| 128^3 | 79.90 s | 0.937 s | 85x | 2.1e-7 / 4.5e-7 | 4.9e-7 |

## CUDA variants

| variant | what it adds |
|---|---|
| `naive` | one kernel per operation, error summed on the host every iteration |
| `fused` | modulus projection with error partials in one kernel, support and update in another; float4 loads |
| `graph` | warp-shuffle error reduction on the device, iterations replayed from a CUDA graph |
| `batched` (default) | `graph` with `Options::batch` starts per batched cuFFT plan |
| `half` | `graph` with x and the wave in fp16 and fp16 cuFFT; error floor near 1e-3, power-of-two sizes |
| `callback` | `graph` with the modulus projection and the update in cuFFT LTO store callbacks; needs nvJitLink and NVRTC at run time |
| `mixed` | `half`'s fp16 transforms for HIO and RAAR, but x and every ER stage in fp32, so the Fourier error has no fp16 floor; power-of-two sizes |

HIO, single start, ms per iteration (RTX 5070, AMD Ryzen 5 7500F, Windows 11,
CUDA 13.4; `qpcu_bench --iters 200`):

| size | CPU reference | naive | fused | graph | half | callback |
|---|---:|---:|---:|---:|---:|---:|
| 256^2 | 0.52 | 0.135 | 0.102 | 0.011 | 0.010 | 0.019 |
| 1024^2 | 7.23 | 0.194 | 0.139 | 0.059 | 0.111 | 0.070 |
| 2048^2 | - | 0.742 | 0.527 | 0.452 | 0.448 | 0.519 |
| 128^3 | 16.24 | 0.287 | 0.191 | 0.113 | 0.084 | 0.143 |
| 256^3 | - | 5.581 | 4.184 | 4.115 | 2.299 | 3.251 |

Measured with Nsight Compute at 256^3, the element-wise kernels of `graph` move
43.7 bytes per element (modeled 45) at 567 GB/s, 89% of the 672 GB/s DRAM peak,
and cuFFT takes two thirds of the iteration: each 3D transform is three passes,
91 bytes per element per pair where the model assumed 32. Folding them
into cuFFT callbacks saves 21% there in full precision, but is 15 to 73% slower
at the sizes whose working set fits the 48 MiB L2. The `mixed` variant runs
HIO 400 + ER 100 at 256^3 in 1.49 s against 2.08 s for `graph` (`half`: 1.16 s),
and in the accuracy tests it reaches float-level Fourier error where `half`
stops near 1e-3. Batching starts into one
plan is 2.5 times faster per start at 256^2 and up to 3 times slower at 1024^2,
where it pushes the working set out of the L2 (DRAM traffic per start rises
sevenfold, the L2 hit rate falls from 90% to 43%). The derivations, the
measured DRAM traffic next to the byte model, the multi-start and fp16 accuracy
tables, and what was not done are in [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md).

Against QoraPhase on the same machine (HIO, ms per iteration, best of five,
`bench/compare_qoraphase.py`). JAX ships CUDA wheels for Linux only, so JAX ran
on the CPU here:

| size | QoraPhase, JAX 0.12 CPU | QoraPhaseCU CPU reference (OpenMP) | QoraPhaseCU CUDA |
|---|---:|---:|---:|
| 256^2 | 0.406 | 0.439 | 0.009 |
| 1024^2 | 5.003 | 6.321 | 0.058 |
| 128^3 | 14.447 | 14.140 | 0.113 |

## What this does not do

- No ensemble alignment or averaging and no input diagnostics of its own;
  `Ensemble.to_qoraphase()` hands the runs to QoraPhase for those.
  `aligned_error` aligns to whole pixels for comparison only.
- No pluggable forward model: the propagator is the unitary FFT.
- No positivity or reality constraint, no partial coherence.
- No file I/O.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the layout and how it
maps onto QoraPhase.

## Development

```bash
cmake --preset cpu-debug && cmake --build --preset cpu-debug && ctest --preset cpu-debug
uv build --wheel && uv venv && uv pip install dist/*.whl pytest && uv run --no-project pytest python/tests
./build/cuda-release/bench/qpcu_bench --sizes 256x256,1024x1024
```

## License

MIT, see [LICENSE](LICENSE).

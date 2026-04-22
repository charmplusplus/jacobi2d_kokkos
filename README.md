# Jacobi2D MPI+Kokkos Implementation

A 2D Jacobi stencil implementation using MPI for inter-process communication and Kokkos for GPU acceleration. Designed for comparison with the Charm++Kokkos implementation.

## Building

### Using CMake (Recommended)

```bash
mkdir build && cd build
cmake .. -DKokkos_ROOT=/path/to/kokkos/install
make
```

For CUDA backend with GPU-aware MPI:
```bash
cmake .. -DKokkos_ROOT=/path/to/kokkos/install -DUSE_GPU_AWARE_MPI=ON
```

### Using Makefile

Adjust `KOKKOS_PATH`, `KOKKOS_DEVICES`, and `KOKKOS_ARCH` in the Makefile, then:
```bash
make
```

## Usage

```bash
mpirun -np <N> ./jacobi2d [options]
```

### Options
| Option | Description | Default |
|--------|-------------|---------|
| `-W <width>` | Grid width | 16384 |
| `-H <height>` | Grid height | 16384 |
| `-w <width>` | Block width per rank | 4096 |
| `-h <height>` | Block height per rank | 4096 |
| `-i <iters>` | Number of iterations | 100 |
| `-u <warmup>` | Warmup iterations | 10 |
| `-p` | Print elements | off |
| `-g` | Use GPU-aware MPI | off |

### Example

```bash
# Run on 4 ranks (2x2 decomposition)
mpirun -np 4 ./jacobi2d -W 8192 -H 8192 -w 4096 -h 4096 -i 100 -u 10

# Small test with output
mpirun -np 4 ./jacobi2d -W 16 -H 16 -w 8 -h 8 -i 10 -p
```

## Comparison with Charm++ Version

The command-line interface matches the Charm++ version for easy comparison:
```bash
# MPI+Kokkos
mpirun -np 4 ./jacobi2d -W 16384 -H 16384 -w 4096 -h 4096 -i 100 -u 10

# Charm++ (for comparison)
./charmrun +p4 ./jacobi2d -W 16384 -H 16384 -w 4096 -h 4096 -i 100 -u 10
```

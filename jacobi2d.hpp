#ifndef JACOBI2D_HPP
#define JACOBI2D_HPP

#include <Kokkos_Core.hpp>

#ifdef TEST_CORRECTNESS
typedef int DataType;
#else
typedef double DataType;
#endif

// 2D indexing macro (row-major with ghost cells)
#define IDX(x, y, pitch) ((pitch) * (y) + (x))

enum Direction { LEFT = 0, RIGHT = 1, TOP = 2, BOTTOM = 3 };

// Configuration structure
struct Config {
    int grid_width;
    int grid_height;
    int block_width;
    int block_height;
    int n_iters;
    int warmup_iters;
    bool print_elements;
    bool use_gpu_aware_mpi;
};

// Kokkos type aliases
using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostMemSpace = Kokkos::HostSpace;

#ifdef KOKKOS_ENABLE_CUDA
using HostPinnedSpace = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
using HostPinnedSpace = Kokkos::HIPHostPinnedSpace;
#else
using HostPinnedSpace = HostMemSpace;
#endif

using RangePolicy = Kokkos::RangePolicy<ExecSpace>;
using MDRangePolicy = Kokkos::MDRangePolicy<Kokkos::Rank<2>, ExecSpace>;

using DeviceView = Kokkos::View<DataType*, MemSpace>;
using HostView = Kokkos::View<DataType*, HostPinnedSpace>;

#endif // JACOBI2D_HPP

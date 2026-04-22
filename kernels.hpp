#ifndef KERNELS_HPP
#define KERNELS_HPP

#include "jacobi2d.hpp"

// Initialize temperature array to zero
inline void invokeInitKernel(DeviceView d_temperature, int block_width,
                             int block_height, ExecSpace exec_space) {
    Kokkos::deep_copy(exec_space, d_temperature, 0);
}

// Set boundary conditions on domain edges
inline void invokeBoundaryKernels(DeviceView d_temperature, int block_width,
                                  int block_height, bool left_bound,
                                  bool right_bound, bool top_bound,
                                  bool bottom_bound, ExecSpace exec_space) {
    const int pitch = block_width + 2;

    if (left_bound) {
        Kokkos::parallel_for("leftBoundary", RangePolicy(exec_space, 0, block_height),
            KOKKOS_LAMBDA(int j) { d_temperature(IDX(0, 1 + j, pitch)) = 1; });
    }
    if (right_bound) {
        Kokkos::parallel_for("rightBoundary", RangePolicy(exec_space, 0, block_height),
            KOKKOS_LAMBDA(int j) { d_temperature(IDX(block_width + 1, 1 + j, pitch)) = 1; });
    }
    if (top_bound) {
        Kokkos::parallel_for("topBoundary", RangePolicy(exec_space, 0, block_width),
            KOKKOS_LAMBDA(int i) { d_temperature(IDX(1 + i, 0, pitch)) = 1; });
    }
    if (bottom_bound) {
        Kokkos::parallel_for("bottomBoundary", RangePolicy(exec_space, 0, block_width),
            KOKKOS_LAMBDA(int i) { d_temperature(IDX(1 + i, block_height + 1, pitch)) = 1; });
    }
}

// Jacobi 5-point stencil kernel
inline void invokeJacobiKernel(DeviceView d_temperature, DeviceView d_new_temperature,
                               int block_width, int block_height, ExecSpace exec_space) {
    const int pitch = block_width + 2;

    Kokkos::parallel_for("jacobi",
        MDRangePolicy(exec_space, {1, 1}, {block_width + 1, block_height + 1}),
        KOKKOS_LAMBDA(int i, int j) {
            d_new_temperature(IDX(i, j, pitch)) =
                (d_temperature(IDX(i - 1, j, pitch)) +
                 d_temperature(IDX(i + 1, j, pitch)) +
                 d_temperature(IDX(i, j - 1, pitch)) +
                 d_temperature(IDX(i, j + 1, pitch)) +
                 d_temperature(IDX(i, j, pitch))) * 0.2;
        });
}

#endif // KERNELS_HPP

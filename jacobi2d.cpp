#include <mpi.h>
#include <Kokkos_Core.hpp>
#include <iostream>
#include <cstring>
#include <cmath>
#include <unistd.h>

#include "jacobi2d.hpp"
#include "kernels.hpp"
#include "comms.hpp"

// Helper removed (logic moved to Comms)

Config parseArgs(int argc, char* argv[]) {
    Config config;
    config.grid_width = 16384;
    config.grid_height = 16384;
    config.block_width = 0; // Unused for non-uniform, but kept for struct compat
    config.block_height = 0;
    config.n_iters = 100;
    config.warmup_iters = 10;
    config.print_elements = false;
    config.use_gpu_aware_mpi = false;

    int c;
    while ((c = getopt(argc, argv, "W:H:w:h:i:u:pg")) != -1) {
        switch (c) {
            case 'W': config.grid_width = atoi(optarg); break;
            case 'H': config.grid_height = atoi(optarg); break;
            case 'w': /* ignored */ break; 
            case 'h': /* ignored */ break;
            case 'i': config.n_iters = atoi(optarg); break;
            case 'u': config.warmup_iters = atoi(optarg); break;
            case 'p': config.print_elements = true; break;
            case 'g': config.use_gpu_aware_mpi = true; break;
            default:
                std::cerr << "Usage: " << argv[0]
                          << " -W [grid width] -H [grid height]"
                          << " -i [iterations] -u [warmup] -p (print) -g (GPU-aware MPI)\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    return config;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    // Parse arguments before Kokkos init (so --kokkos-* args work)
    Config config = parseArgs(argc, argv);

    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Compute 2D process decomposition from MPI size (similar to charm++ chare decomposition)
    // Find factors closest to square root for balanced decomposition
    int n_procs_x = 1, n_procs_y = world_size;
    for (int i = static_cast<int>(std::sqrt(world_size)); i >= 1; i--) {
        if (world_size % i == 0) {
            n_procs_x = i;
            n_procs_y = world_size / i;
            break;
        }
    }

    // Get local rank for GPU mapping
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &local_comm);
    int local_rank;
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    // Initialize Kokkos with GPU device based on local rank
    Kokkos::InitializationSettings settings;
    settings.set_device_id(local_rank);
    Kokkos::initialize(settings);
    {
        // Initialize TeaLeaf-style comms with global dimensions
        Comms comms;
        comms.init(argc, argv, config.grid_width, config.grid_height, n_procs_x, n_procs_y);

        // Get local block dimensions from Comms (calculated based on rank)
        const int block_width = comms.block_width;
        const int block_height = comms.block_height;

        // Print configuration from rank 0
        if (comms.rank == 0) {
            std::cout << "\n[MPI+Kokkos 2D Jacobi - TeaLeaf style]\n";
            std::cout << "Grid: " << config.grid_width << " x " << config.grid_height
                      << ", Procs: " << n_procs_x << " x " << n_procs_y
                      << ", Iterations: " << config.n_iters
                      << ", Warm-up: " << config.warmup_iters
                      << ", Print: " << config.print_elements << "\n\n";
        }

        const int pitch = block_width + 2;
        const size_t total_size = static_cast<size_t>(pitch) * (block_height + 2);

        // Allocate field arrays
        DeviceView d_temperature("d_temperature", total_size);
        DeviceView d_new_temperature("d_new_temperature", total_size);

        // Host buffer for printing
        HostView h_temperature;
        if (config.print_elements) {
            h_temperature = HostView("h_temperature", total_size);
        }

        ExecSpace exec_space;

        invokeInitKernel(d_temperature, block_width, block_height, exec_space);
        invokeInitKernel(d_new_temperature, block_width, block_height, exec_space);

        invokeBoundaryKernels(d_temperature, block_width, block_height,
                              comms.is_left_boundary(), comms.is_right_boundary(),
                              comms.is_top_boundary(), comms.is_bottom_boundary(),
                              exec_space);
        invokeBoundaryKernels(d_new_temperature, block_width, block_height,
                              comms.is_left_boundary(), comms.is_right_boundary(),
                              comms.is_top_boundary(), comms.is_bottom_boundary(),
                              exec_space);

        Kokkos::fence();
        MPI_Barrier(comms.cart_comm);

        double start_time = 0.0;
        double total_time = 0.0;

        // Main iteration loop
        for (int iter = 1; iter <= config.warmup_iters + config.n_iters; iter++) {
            if (iter == config.warmup_iters + 1) {
                Kokkos::fence();
                MPI_Barrier(comms.cart_comm);
                start_time = MPI_Wtime();
            }

            comms.halo_exchange(d_temperature, exec_space);

            invokeJacobiKernel(d_temperature, d_new_temperature, block_width, block_height, exec_space);

            std::swap(d_temperature, d_new_temperature);

            Kokkos::fence();
        }

        MPI_Barrier(comms.cart_comm);
        total_time = MPI_Wtime() - start_time;

        if (comms.rank == 0) {
            std::cout << "Total time: " << total_time << " s\n";
            std::cout << "Average iteration time: " << (total_time / config.n_iters) * 1e6 << " us\n";
        }

        if (config.print_elements) {
            Kokkos::deep_copy(h_temperature, d_temperature);
            Kokkos::fence();

            for (int r = 0; r < comms.size; r++) {
                if (comms.rank == r) {
                    std::cout << "[" << comms.coords[0] << "," << comms.coords[1] << "]\n";
                    for (int j = 0; j < block_height + 2; j++) {
                        for (int i = 0; i < pitch; i++) {
#ifdef TEST_CORRECTNESS
                            std::cout << h_temperature(j * pitch + i) << " ";
#else
                            std::cout << std::fixed << h_temperature(j * pitch + i) << " ";
#endif
                        }
                        std::cout << "\n";
                    }
                    std::cout << std::flush;
                }
                MPI_Barrier(comms.cart_comm);
            }
        }

        comms.finalize();
    }

    Kokkos::finalize();
    MPI_Finalize();

    return 0;
}

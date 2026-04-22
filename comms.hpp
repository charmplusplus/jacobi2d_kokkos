#ifndef COMMS_HPP
#define COMMS_HPP

#include <mpi.h>
#include <Kokkos_Core.hpp>
#include "jacobi2d.hpp"

// TeaLeaf-style Comms class for MPI halo exchange
class Comms {
public:
    MPI_Comm cart_comm;
    int rank;
    int size;
    int coords[2];
    int dims[2];

    // Neighbors (MPI_PROC_NULL if boundary)
    int left, right, top, bottom;

    // Send/receive buffers (host pinned memory for MPI)
    HostView h_send_left, h_send_right, h_send_top, h_send_bottom;
    HostView h_recv_left, h_recv_right, h_recv_top, h_recv_bottom;

    // Device buffers for packing
    DeviceView d_send_left, d_send_right, d_send_top, d_send_bottom;
    DeviceView d_recv_left, d_recv_right, d_recv_top, d_recv_bottom;

    int block_width;
    int block_height;
    int depth;  // Halo depth (1 for this stencil)

    Comms() = default;

    void init(int argc, char** argv, int global_w, int global_h, int nx, int ny) {
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        // Create 2D Cartesian topology
        dims[0] = nx;
        dims[1] = ny;
        int periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);
        MPI_Cart_coords(cart_comm, rank, 2, coords);

        // Calculate local block dimensions with remainder distribution
        int base_w = global_w / nx;
        int rem_w = global_w % nx;
        block_width = base_w + (coords[0] < rem_w ? 1 : 0);

        int base_h = global_h / ny;
        int rem_h = global_h % ny;
        block_height = base_h + (coords[1] < rem_h ? 1 : 0);

        depth = 1;

        // Find neighbors using Cart_shift
        MPI_Cart_shift(cart_comm, 0, 1, &left, &right);
        MPI_Cart_shift(cart_comm, 1, 1, &top, &bottom);

#ifndef GPU_AWARE_MPI
        // Allocate host buffers (pinned for async transfers)
        h_send_left = HostView("h_send_left", block_height * depth);
        h_send_right = HostView("h_send_right", block_height * depth);
        h_send_top = HostView("h_send_top", block_width * depth);
        h_send_bottom = HostView("h_send_bottom", block_width * depth);

        h_recv_left = HostView("h_recv_left", block_height * depth);
        h_recv_right = HostView("h_recv_right", block_height * depth);
        h_recv_top = HostView("h_recv_top", block_width * depth);
        h_recv_bottom = HostView("h_recv_bottom", block_width * depth);
#endif

        // Allocate device buffers for pack/unpack
        d_send_left = DeviceView("d_send_left", block_height * depth);
        d_send_right = DeviceView("d_send_right", block_height * depth);
        d_send_top = DeviceView("d_send_top", block_width * depth);
        d_send_bottom = DeviceView("d_send_bottom", block_width * depth);

        d_recv_left = DeviceView("d_recv_left", block_height * depth);
        d_recv_right = DeviceView("d_recv_right", block_height * depth);
        d_recv_top = DeviceView("d_recv_top", block_width * depth);
        d_recv_bottom = DeviceView("d_recv_bottom", block_width * depth);
    }

    void finalize() {
        MPI_Comm_free(&cart_comm);
    }

    bool is_left_boundary() const { return left == MPI_PROC_NULL; }
    bool is_right_boundary() const { return right == MPI_PROC_NULL; }
    bool is_top_boundary() const { return top == MPI_PROC_NULL; }
    bool is_bottom_boundary() const { return bottom == MPI_PROC_NULL; }

    void pack_left(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        const int bh = block_height;
        auto buf = d_send_left;
        Kokkos::parallel_for("pack_left", RangePolicy(exec, 0, bh),
            KOKKOS_LAMBDA(int j) {
                buf(j) = field(IDX(1, 1 + j, pitch));
            });
    }

    void pack_right(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        const int bw = block_width;
        const int bh = block_height;
        auto buf = d_send_right;
        Kokkos::parallel_for("pack_right", RangePolicy(exec, 0, bh),
            KOKKOS_LAMBDA(int j) {
                buf(j) = field(IDX(bw, 1 + j, pitch));
            });
    }

    void pack_top(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        auto buf = d_send_top;
        Kokkos::parallel_for("pack_top", RangePolicy(exec, 0, block_width),
            KOKKOS_LAMBDA(int i) {
                buf(i) = field(IDX(1 + i, 1, pitch));
            });
    }

    void pack_bottom(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        const int bh = block_height;
        auto buf = d_send_bottom;
        Kokkos::parallel_for("pack_bottom", RangePolicy(exec, 0, block_width),
            KOKKOS_LAMBDA(int i) {
                buf(i) = field(IDX(1 + i, bh, pitch));
            });
    }

    void unpack_left(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        const int bh = block_height;
        auto buf = d_recv_left;
        Kokkos::parallel_for("unpack_left", RangePolicy(exec, 0, bh),
            KOKKOS_LAMBDA(int j) {
                field(IDX(0, 1 + j, pitch)) = buf(j);
            });
    }

    void unpack_right(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        const int bw = block_width;
        const int bh = block_height;
        auto buf = d_recv_right;
        Kokkos::parallel_for("unpack_right", RangePolicy(exec, 0, bh),
            KOKKOS_LAMBDA(int j) {
                field(IDX(bw + 1, 1 + j, pitch)) = buf(j);
            });
    }

    void unpack_top(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        auto buf = d_recv_top;
        Kokkos::parallel_for("unpack_top", RangePolicy(exec, 0, block_width),
            KOKKOS_LAMBDA(int i) {
                field(IDX(1 + i, 0, pitch)) = buf(i);
            });
    }

    void unpack_bottom(DeviceView field, ExecSpace exec) {
        const int pitch = block_width + 2;
        const int bh = block_height;
        auto buf = d_recv_bottom;
        Kokkos::parallel_for("unpack_bottom", RangePolicy(exec, 0, block_width),
            KOKKOS_LAMBDA(int i) {
                field(IDX(1 + i, bh + 1, pitch)) = buf(i);
            });
    }

    void halo_exchange_pack(DeviceView field, ExecSpace exec) {
        if (!is_left_boundary()) pack_left(field, exec);
        if (!is_right_boundary()) pack_right(field, exec);
        if (!is_top_boundary()) pack_top(field, exec);
        if (!is_bottom_boundary()) pack_bottom(field, exec);
        Kokkos::fence();

#ifndef GPU_AWARE_MPI
        if (!is_left_boundary()) Kokkos::deep_copy(h_send_left, d_send_left);
        if (!is_right_boundary()) Kokkos::deep_copy(h_send_right, d_send_right);
        if (!is_top_boundary()) Kokkos::deep_copy(h_send_top, d_send_top);
        if (!is_bottom_boundary()) Kokkos::deep_copy(h_send_bottom, d_send_bottom);
#endif
    }

    void halo_exchange_comms() {
        MPI_Status status;

#ifdef GPU_AWARE_MPI
        MPI_Sendrecv(
            d_send_left.data(), block_height, MPI_DOUBLE, left, 0,
            d_recv_right.data(), block_height, MPI_DOUBLE, right, 0,
            cart_comm, &status);

        MPI_Sendrecv(
            d_send_right.data(), block_height, MPI_DOUBLE, right, 1,
            d_recv_left.data(), block_height, MPI_DOUBLE, left, 1,
            cart_comm, &status);

        MPI_Sendrecv(
            d_send_top.data(), block_width, MPI_DOUBLE, top, 2,
            d_recv_bottom.data(), block_width, MPI_DOUBLE, bottom, 2,
            cart_comm, &status);

        MPI_Sendrecv(
            d_send_bottom.data(), block_width, MPI_DOUBLE, bottom, 3,
            d_recv_top.data(), block_width, MPI_DOUBLE, top, 3,
            cart_comm, &status);
#else
        MPI_Sendrecv(
            h_send_left.data(), block_height, MPI_DOUBLE, left, 0,
            h_recv_right.data(), block_height, MPI_DOUBLE, right, 0,
            cart_comm, &status);

        MPI_Sendrecv(
            h_send_right.data(), block_height, MPI_DOUBLE, right, 1,
            h_recv_left.data(), block_height, MPI_DOUBLE, left, 1,
            cart_comm, &status);

        MPI_Sendrecv(
            h_send_top.data(), block_width, MPI_DOUBLE, top, 2,
            h_recv_bottom.data(), block_width, MPI_DOUBLE, bottom, 2,
            cart_comm, &status);

        MPI_Sendrecv(
            h_send_bottom.data(), block_width, MPI_DOUBLE, bottom, 3,
            h_recv_top.data(), block_width, MPI_DOUBLE, top, 3,
            cart_comm, &status);
#endif
    }

    void halo_exchange_unpack(DeviceView field, ExecSpace exec) {
#ifndef GPU_AWARE_MPI
        if (!is_right_boundary()) Kokkos::deep_copy(d_recv_right, h_recv_right);
        if (!is_left_boundary()) Kokkos::deep_copy(d_recv_left, h_recv_left);
        if (!is_bottom_boundary()) Kokkos::deep_copy(d_recv_bottom, h_recv_bottom);
        if (!is_top_boundary()) Kokkos::deep_copy(d_recv_top, h_recv_top);
#endif
        if (!is_left_boundary()) unpack_left(field, exec);
        if (!is_right_boundary()) unpack_right(field, exec);
        if (!is_top_boundary()) unpack_top(field, exec);
        if (!is_bottom_boundary()) unpack_bottom(field, exec);
        Kokkos::fence();
    }

    void halo_exchange(DeviceView field, ExecSpace exec) {
        halo_exchange_pack(field, exec);
        halo_exchange_comms();
        halo_exchange_unpack(field, exec);
    }
};

#endif // COMMS_HPP

cmake_minimum_required(VERSION 3.16)
project(jacobi2d_kokkos LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Kokkos
find_package(Kokkos REQUIRED)

# Find MPI
find_package(MPI REQUIRED)

# Option for GPU-aware MPI
option(USE_GPU_AWARE_MPI "Enable GPU-aware MPI support" OFF)

# Create executable
add_executable(jacobi2d jacobi2d.cpp)

# Link libraries
target_link_libraries(jacobi2d
    Kokkos::kokkos
    MPI::MPI_CXX
)

# Include directories
target_include_directories(jacobi2d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Optional: Test correctness mode (use int instead of double)
option(TEST_CORRECTNESS "Use int data type for testing" OFF)
if(TEST_CORRECTNESS)
    target_compile_definitions(jacobi2d PRIVATE TEST_CORRECTNESS)
endif()

# Print configuration
message(STATUS "Kokkos version: ${Kokkos_VERSION}")
message(STATUS "MPI include: ${MPI_CXX_INCLUDE_DIRS}")
message(STATUS "GPU-aware MPI: ${USE_GPU_AWARE_MPI}")

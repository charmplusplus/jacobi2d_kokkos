# Makefile for jacobi2d_kokkos
# Adjust KOKKOS_PATH and compiler settings for your system

# Kokkos settings
KOKKOS_PATH ?= $(HOME)/kokkos
KOKKOS_DEVICES ?= Cuda
KOKKOS_ARCH ?= Ampere80
KOKKOS_CUDA_OPTIONS ?= enable_lambda

# Compiler
CXX = $(KOKKOS_PATH)/bin/nvcc_wrapper
MPICXX = mpicxx

# Flags
CXXFLAGS = -O3 -std=c++17
LDFLAGS =

# Include Kokkos Makefile
include $(KOKKOS_PATH)/Makefile.kokkos

# Source files
SRC = jacobi2d.cpp
OBJ = $(SRC:.cpp=.o)
TARGET = jacobi2d

# Build rules
all: $(TARGET)

$(TARGET): $(OBJ) $(KOKKOS_LINK_DEPENDS)
	$(MPICXX) $(KOKKOS_LDFLAGS) -o $@ $< $(KOKKOS_LIBS) $(LDFLAGS)

%.o: %.cpp jacobi2d.hpp kernels.hpp $(KOKKOS_CPP_DEPENDS)
	$(MPICXX) $(KOKKOS_CPPFLAGS) $(KOKKOS_CXXFLAGS) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(TARGET)

.PHONY: all clean

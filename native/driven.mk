CXX ?= c++
MUJOCO ?= work/mujoco
.PHONY: driven
driven: build/driven
build/driven: examples/mujoco/driven.cpp
	mkdir -p build
	$(CXX) -O3 -ffp-contract=off -std=c++17 -Wall -Wextra -pedantic -I"$(MUJOCO)/include" -L"$(MUJOCO)/lib" -Wl,-rpath,"$(abspath $(MUJOCO))/lib" $< -lmujoco -o $@

CXX ?= c++
MUJOCO ?= work/mujoco
ELASTICITY = $(MUJOCO)/plugin/elasticity
FLAGS = -O3 -DNDEBUG -std=c++17 -ffp-contract=off
.PHONY: table
table: build/table
build/table: native/table.cpp $(ELASTICITY)/cable.cc $(ELASTICITY)/elasticity.cc $(ELASTICITY)/elasticity.h $(ELASTICITY)/cable.h
	mkdir -p build
	$(CXX) $(FLAGS) -I"$(MUJOCO)" -I"$(MUJOCO)/include" $< "$(ELASTICITY)/cable.cc" "$(ELASTICITY)/elasticity.cc" -L"$(MUJOCO)/lib" -lmujoco -Wl,-rpath,"$(abspath $(MUJOCO))/lib" -o $@

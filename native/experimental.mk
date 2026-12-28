# Extension targets kept separate from the original study's frozen Makefile.
CXX ?= c++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
WASM_CXX ?= clang++
.PHONY: all wasm

all: build/probe.so
build:
	mkdir -p build

build/probe.so: native/probe.cpp | build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

build/fixture: examples/mujoco/fixture.cpp | build
	$(CXX) $(FLAGS) -I"$(MUJOCO)/include" -L"$(MUJOCO)/lib" -Wl,-rpath,"$(MUJOCO)/lib" $< -lmujoco -o $@

wasm: web/probe.wasm
web/probe.wasm: native/probe.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_protect,--export=__heap_base,--export-memory,-z,stack-size=131072 $< -o $@

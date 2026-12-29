CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -pedantic
.PHONY: beam wasm
beam: build/beam.so
build/beam.so: native/beam.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/beam.wasm
web/beam.wasm: native/beam.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_beam,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

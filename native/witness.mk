CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: witness wasm
witness: build/witness.so
build/witness.so: native/witness.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/witness.wasm
web/witness.wasm: native/witness.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_witness,--export=__heap_base,--export-memory,-z,stack-size=131072 $< -o $@

CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: buckle wasm
buckle: build/buckle.so
build/buckle.so: native/buckle.cpp native/planar.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/buckle.wasm
web/buckle.wasm: native/buckle.cpp native/planar.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_buckle,--export=rf_planar,--export=__heap_base,--export-memory,-z,stack-size=524288 $< -o $@

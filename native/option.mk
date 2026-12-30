CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: option wasm
option: build/option.so
build/option.so: native/option.cpp native/planar.cpp native/buckle.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/option.wasm
web/option.wasm: native/option.cpp native/planar.cpp native/buckle.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_buckle,--export=rf_planar,--export=rf_options,--export=__heap_base,--export-memory,-z,stack-size=524288 $< -o $@

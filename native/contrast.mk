CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: contrast wasm
contrast: build/contrast.so
build/contrast.so: native/contrast.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/contrast.wasm
web/contrast.wasm: native/contrast.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_contrast,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

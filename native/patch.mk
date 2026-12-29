CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: patch wasm
patch: build/patch.so
build/patch.so: native/patch.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/patch.wasm
web/patch.wasm: native/patch.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_patch,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

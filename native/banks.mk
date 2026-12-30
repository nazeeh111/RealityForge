CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: banks wasm
banks: build/banks.so
build/banks.so: native/banks.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/banks.wasm
web/banks.wasm: native/banks.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_banks,--export=__heap_base,--export-memory,-z,stack-size=524288 $< -o $@

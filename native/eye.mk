CXX ?= c++
WASM_CXX ?= clang++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: eye wasm
eye: build/eye.so
build/eye.so: native/eye.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/eye.wasm
web/eye.wasm: native/eye.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_eye,--export=rf_board_head,--export=rf_pair,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

.PHONY: trace
trace: build/trace.so
build/trace.so: native/trace.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@
wasm: web/trace.wasm
web/trace.wasm: native/trace.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_trace,--export=rf_trace_bytes,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

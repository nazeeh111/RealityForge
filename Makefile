CXX ?= c++
CXXFLAGS ?= -O3 -ffp-contract=off -std=c++17 -Wall -Wextra -pedantic
WASM_CXX ?= clang++
WASM_LD ?= wasm-ld
BLOOD ?= blood
PYTHON ?= python3
.PHONY: all test wasm plan serve
all: build/solver.so

build:
	mkdir -p build

build/solver.so: native/solver.cpp | build
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@

wasm: web/solver.wasm
web/solver.wasm: native/solver.cpp
	$(WASM_CXX) $(CXXFLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_solve,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

test: all
	$(PYTHON) -m unittest discover -s tests -v

serve: all
	$(PYTHON) -m forge.serve

# Optional rebuild. The compiler maintains a user cache outside the checkout.
WASM_CC ?= clang
plan: | build
	cd native/decision && "$(BLOOD)" check && "$(BLOOD)" build decision --release --emit cdylib --emit-header ../../build/decision.h -o ../../build/decision.so
	cd native/decision && BLOOD_CC="$(WASM_CC)" BLOOD_WASM_LD="$(WASM_LD)" "$(BLOOD)" build decision --release --target wasm32-unknown-unknown --emit cdylib -o ../../web/decision.wasm

CXX ?= c++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: planar
planar: build/planar.so
build/planar.so: native/planar.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

.PHONY: ribbon
ribbon: build/ribbon.so
build/ribbon.so: native/ribbon.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

.PHONY: spring board
board: spring planar ribbon
spring: build/spring.so
build/spring.so: native/spring.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

WASM_CXX ?= clang++
.PHONY: wasm
wasm: web/planar.wasm
web/planar.wasm: native/planar.cpp
	$(WASM_CXX) $(FLAGS) --target=wasm32-unknown-unknown -nostdlib -fno-builtin -fno-exceptions -fno-rtti -Wl,--no-entry,--export=rf_planar,--export=__heap_base,--export-memory,-z,stack-size=262144 $< -o $@

.PHONY: separation
board: separation
separation: build/separation.so
build/separation.so: native/separation.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

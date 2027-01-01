CXX ?= c++
FLAGS = -O3 -ffp-contract=off -Wall -Wextra -pedantic -std=c++17
.PHONY: instant
instant: build/instant.so
build/instant.so: native/instant.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -fPIC -shared $< -o $@

CXX ?= c++
FLAGS = -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -pedantic
.PHONY: stream
stream: build/stream
build/stream: native/stream.cpp native/solver.cpp
	mkdir -p build
	$(CXX) $(FLAGS) native/stream.cpp native/solver.cpp -o $@

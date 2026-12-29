# Optional acceleration for the repeated sensor perturbation study.
CXX ?= c++
FLAGS = -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -pedantic
.PHONY: batch
batch: build/batch.so
build/batch.so: native/batch.cpp
	mkdir -p build
	$(CXX) $(FLAGS) -shared -fPIC $< -o $@

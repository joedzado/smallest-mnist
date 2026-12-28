CXX      ?= /usr/bin/clang++
CXXFLAGS := -std=c++23 -O3 -mcpu=native -fno-exceptions -fno-rtti -flto

.PHONY: all data test bench clean

all: top5/s88 top5/fast top5/replicate

top5/s88: top5/s88.cpp include/sandergi88.hpp
	$(CXX) $(CXXFLAGS) -nostdlib++ -Wl,-dead_strip -o $@ $<
	strip -x $@

top5/fast: top5/fast.cpp include/sandergi88.hpp include/sandergi126.hpp
	$(CXX) $(CXXFLAGS) -nostdlib++ -Wl,-dead_strip -o $@ $<
	strip -x $@

top5/replicate: top5/replicate.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

data:
	mkdir -p mnist-data
	curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz -o mnist-data/t10k-images-idx3-ubyte.gz
	curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz -o mnist-data/t10k-labels-idx1-ubyte.gz
	gunzip -kf mnist-data/t10k-images-idx3-ubyte.gz mnist-data/t10k-labels-idx1-ubyte.gz

test: all
	./top5/s88 --threads=1 --verify=top5/s88_golden.pred
	./top5/s88 --threads=11 --verify=top5/s88_golden.pred
	$(CXX) -std=c++23 -O3 -DMNIST_FORCE_SCALAR -fno-exceptions -fno-rtti -nostdlib++ -o top5/s88_scalar top5/s88.cpp
	./top5/s88_scalar --threads=1 --verify=top5/s88_golden.pred
	rm -f top5/s88_scalar
	./top5/replicate
	shasum -a 256 top5/*.jelly

bench: all
	./top5/s88 --threads=1 --iters=100
	./top5/s88 --threads=11 --iters=400
	./top5/fast --mmap
	./top5/replicate

clean:
	rm -f top5/s88 top5/fast top5/replicate

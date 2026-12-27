# make         builds ./blur, with the CUDA version if nvcc is found
# make test    compares the results with cv::boxFilter and simple loops
# make bench   measures the speed and draws the plots (needs Python with matplotlib)
# make compare measures the other known methods with repeated box blurs

CXXFLAGS  = -std=c++17 -O3 -march=native -Wall $(shell pkg-config --cflags opencv4)
NVCCFLAGS = -std=c++17 -O3 -arch=native $(shell pkg-config --cflags opencv4)
LIBS      = $(shell pkg-config --libs-only-L opencv4) \
            -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
LINK      = $(CXX)

ifneq ($(shell which nvcc),)
  CUDA      = build/gaussian_blur_cuda.o build/splat_blur_cuda.o build/known_methods_cuda.o
  CXXFLAGS += -DWITH_CUDA
  LINK      = nvcc
  LIBS     += -lnppif -lnppc
endif

blur: build/main
	cp $< $@

build/%: build/%.o $(CUDA)
	$(LINK) $^ -o $@ $(LIBS)

test: build/test build/test_splat
	build/test
	build/test_splat

bench: build/benchmark build/benchmark_splat
	build/benchmark > docs/benchmark.csv
	build/benchmark_splat > docs/splat.csv
	python3 src/plot.py docs

compare: build/compare
	build/compare > docs/comparison.csv
	cat docs/comparison.csv

build/%.o: src/%.cpp src/*.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%.o: src/%.cu src/*.h
	@mkdir -p build
	nvcc $(NVCCFLAGS) -c $< -o $@

clean:
	rm -rf build blur

.SECONDARY:
.PHONY: test bench compare clean

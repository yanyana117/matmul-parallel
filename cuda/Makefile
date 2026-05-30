# A30 is Ampere, compute capability 8.0 -> sm_80.
NVCC    = nvcc
ARCH    = -arch=sm_80
NVFLAGS = -O2 $(ARCH)
TARGET  = matmul_cuda

all: $(TARGET)

$(TARGET): matmul_cuda.cu
	$(NVCC) $(NVFLAGS) -o $(TARGET) matmul_cuda.cu

clean:
	rm -f $(TARGET)

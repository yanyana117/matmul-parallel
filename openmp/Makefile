CC      = gcc
CFLAGS  = -O2 -fopenmp -Wall
TARGET  = matmul_openmp

all: $(TARGET)

$(TARGET): matmul_openmp.c
	$(CC) $(CFLAGS) -o $(TARGET) matmul_openmp.c -lm

clean:
	rm -f $(TARGET)

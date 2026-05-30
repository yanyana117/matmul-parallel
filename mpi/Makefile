CC      = mpicc
CFLAGS  = -O2 -Wall
TARGET  = matmul_mpi

all: $(TARGET)

$(TARGET): matmul_mpi.c
	$(CC) $(CFLAGS) -o $(TARGET) matmul_mpi.c -lm

clean:
	rm -f $(TARGET)

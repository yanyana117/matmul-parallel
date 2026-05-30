# Serial baseline. Built with -fopenmp only so omp_get_wtime() is available
# as the shared timing source; no parallel pragmas are present, so it runs
# single-threaded.
CC      = gcc
CFLAGS  = -O2 -fopenmp -Wall
TARGET  = matmul_serial

all: $(TARGET)

$(TARGET): matmul_serial.c
	$(CC) $(CFLAGS) -o $(TARGET) matmul_serial.c -lm

clean:
	rm -f $(TARGET)

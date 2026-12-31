include ../../make.inc

.PHONY: all clean
all: pangulu_cuda.o

pangulu_cuda.o: pangulu_cuda.cu $(wildcard *.h) ../../make.inc makefile
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fPIC -c $< -o $@

clean:
	$(RM) pangulu_cuda.o

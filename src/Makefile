include ../make.inc

.PHONY: all clean
all: pangulu.o pangulu_cuda.o

pangulu.o: pangulu.cpp Makefile ../make.inc
	$(MPICPP) $(MPICPPFLAGS) $(METIS_INC) -MMD -MP -fPIC -c $< -o $@

pangulu_cuda.o: pangulu_cuda.cu Makefile ../make.inc
	$(NVCC) $(NVCCFLAGS) $(METIS_INC) -MMD -MP -Xcompiler -fPIC -c $< -o $@

-include pangulu.d pangulu_cuda.d

clean:
	$(RM) pangulu.o pangulu_cuda.o pangulu.d pangulu_cuda.d

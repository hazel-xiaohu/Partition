include ../make.inc

EXE = PanguLU_output_matrices

.PHONY: all clean
all: $(EXE)

$(EXE): test.o ../lib/libpangulu.a Makefile ../make.inc
	$(MPICPP) test.o ../lib/libpangulu.a $(MPICPPLINK) $(CUDA_LIB) $(METISFLAGS) -lpthread -lm -fopenmp -o $@

test.o: test.cpp ../include/pangulu.h Makefile ../make.inc
	$(MPICPP) $(MPICPPFLAGS) -c $< -o $@

clean:
	$(RM) test.o $(EXE)

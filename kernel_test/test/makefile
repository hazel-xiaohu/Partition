include ../../make.inc

PROGRAMS = ssssm getrf gessm tstrf

.PHONY: all clean
all: $(PROGRAMS)

$(PROGRAMS): %: pangulu_%_test.o ../src/pangulu_cuda.o
	$(CXX) $^ -fopenmp $(CUDA_LIB) -o $@

# The standalone driver uses the original multi-variant GESSM interface.
pangulu_gessm_test.o: $(wildcard ../src/ori/*.h)
pangulu_gessm_test.o: CPPFLAGS += -I../src/ori

%.o: %.cpp $(wildcard ../src/*.h) ../../make.inc makefile
	$(CXX) -O3 -fopenmp $(CUDA_INC) $(CPPFLAGS) -I../src -c $< -o $@

clean:
	$(RM) $(PROGRAMS) $(PROGRAMS:%=pangulu_%_test.o)

include ../make.inc

.PHONY: all clean
all: libpangulu.a

libpangulu.a: ../src/pangulu.o ../src/pangulu_cuda.o
	$(AR) rcs $@ $^

clean:
	$(RM) libpangulu.a

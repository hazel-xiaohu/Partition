.PHONY: all src lib test check kernel_test clean

all: test

src:
	$(MAKE) -C src

lib: src
	$(MAKE) -C lib

test: lib
	$(MAKE) -C test

check: test
	python3 test/check_partition.py

kernel_test:
	$(MAKE) -C kernel_test

clean:
	$(MAKE) -C kernel_test clean
	$(MAKE) -C test clean
	$(MAKE) -C lib clean
	$(MAKE) -C src clean

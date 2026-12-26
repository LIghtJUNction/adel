CC ?= gcc
CFLAGS ?= -O3 -march=native -shared -fPIC

all: libadel_neon.so

libadel_neon.so: adel_neon.c
	$(CC) $(CFLAGS) adel_neon.c -o libadel_neon.so -lm

clean:
	rm -f libadel_neon.so

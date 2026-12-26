CC      = clang
TARGET  = wasm32
CFLAGS  = --target=$(TARGET) --no-standard-libraries -Os -flto -Wall -Wextra
LDFLAGS = -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=196608
OUT_MNIST = ../docs/demo/adel_mnist.wasm
OUT_LP    = ../docs/demo/adel_lie_poisson.wasm

all: $(OUT_MNIST) $(OUT_LP)

$(OUT_MNIST): adel_mnist.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) $(LDFLAGS) -o $(OUT_MNIST) adel_mnist.c
	ls -lh $(OUT_MNIST)

$(OUT_LP): adel_lie_poisson.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=393216 -o $(OUT_LP) adel_lie_poisson.c
	ls -lh $(OUT_LP)

clean:
	rm -f $(OUT_MNIST) $(OUT_LP)

CC      = clang
TARGET  = wasm32
CFLAGS  = --target=$(TARGET) --no-standard-libraries -Os -flto -Wall -Wextra
LDFLAGS = -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=196608
OUT     = ../docs/demo/adel_mnist.wasm

all: $(OUT)

$(OUT): adel_mnist.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) $(LDFLAGS) -o $(OUT) adel_mnist.c
	ls -lh $(OUT)

clean:
	rm -f $(OUT)

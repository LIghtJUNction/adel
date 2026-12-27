CC      = clang
TARGET  = wasm32
CFLAGS  = --target=$(TARGET) --no-standard-libraries -Os -flto -Wall -Wextra
LDFLAGS = -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=196608
OUT_MNIST = ../docs/demo/adel_mnist.wasm
OUT_LP    = ../docs/demo/adel_lie_poisson.wasm
OUT_PADIC = ../docs/demo/adel_padic.wasm
OUT_CP    = ../docs/demo/adel_cartpole.wasm
OUT_GO    = ../docs/demo/adel_go.wasm
OUT_DRONE = ../docs/demo/adel_drone.wasm
OUT_HUM   = ../docs/demo/adel_humanoid.wasm
OUT_HUA   = ../docs/demo/adel_hua.wasm

all: $(OUT_MNIST) $(OUT_LP) $(OUT_PADIC) $(OUT_CP) $(OUT_GO) $(OUT_DRONE) $(OUT_HUM) $(OUT_HUA)

$(OUT_MNIST): adel_mnist.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) $(LDFLAGS) -o $(OUT_MNIST) adel_mnist.c
	ls -lh $(OUT_MNIST)

$(OUT_LP): adel_lie_poisson.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=393216 -o $(OUT_LP) adel_lie_poisson.c
	ls -lh $(OUT_LP)

$(OUT_PADIC): adel_padic.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=131072 -o $(OUT_PADIC) adel_padic.c
	ls -lh $(OUT_PADIC)

$(OUT_CP): adel_cartpole.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=131072 -o $(OUT_CP) adel_cartpole.c
	ls -lh $(OUT_CP)

$(OUT_GO): adel_go.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=1572864 -o $(OUT_GO) adel_go.c
	ls -lh $(OUT_GO)

$(OUT_DRONE): adel_drone.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=131072 -o $(OUT_DRONE) adel_drone.c
	ls -lh $(OUT_DRONE)

$(OUT_HUM): adel_humanoid.c
	mkdir -p ../docs/demo
	$(CC) $(CFLAGS) -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=131072 -o $(OUT_HUM) adel_humanoid.c
	ls -lh $(OUT_HUM)

$(OUT_HUA): adel_hua.c
	mkdir -p ../docs/demo
	$(CC) --target=$(TARGET) --no-standard-libraries -O2 -flto -Wall -Wextra -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -Wl,--initial-memory=4194304 -o $(OUT_HUA) adel_hua.c
	ls -lh $(OUT_HUA)

clean:
	rm -f $(OUT_MNIST) $(OUT_LP) $(OUT_PADIC) $(OUT_CP) $(OUT_GO) $(OUT_DRONE) $(OUT_HUM) $(OUT_HUA)

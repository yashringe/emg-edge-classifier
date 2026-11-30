# Build and test the C runtime. Run "make test" after the Python pipeline has
# written its output (default: ../build/pipeline).
CC ?= cc
PIPE ?= ../build/pipeline
BUILD ?= build
SAN ?=

WARN = -Wall -Wextra -Wpedantic -Werror -Wshadow
CFLAGS = -std=c11 $(WARN) -O2 -Iinclude
ifneq ($(SAN),)
CFLAGS += -g -fno-omit-frame-pointer -fsanitize=address,undefined
LDFLAGS += -fsanitize=address,undefined
endif
LDLIBS = -lm

LIB_SRC = src/emg_sha256.c src/emg_model.c

all: $(BUILD)/emg_infer $(BUILD)/test_model

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/emg_infer: src/emg_main.c $(LIB_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/test_model: tests/test_model.c $(LIB_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

test: all
	$(BUILD)/test_model $(PIPE)/model.bin $(PIPE)/model.sha256 $(PIPE)/golden/windows.txt $(PIPE)/golden/expected.txt $(BUILD)
	$(BUILD)/emg_infer -m $(PIPE)/model.bin -d $(PIPE)/model.sha256 -i $(PIPE)/golden/windows.txt

clean:
	rm -rf $(BUILD)

.PHONY: all test clean

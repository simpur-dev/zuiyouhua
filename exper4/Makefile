CXX      := g++
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude
TARGET   := bp_mnist
SRC      := src/train.cpp
OBJ      := build/train.o
BIN      := build/$(TARGET)

.PHONY: all run test clean

all: $(BIN)

$(OBJ): $(SRC) include/tensor.h include/mnist_loader.h include/bpnn.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN): $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ -lm

# Quick smoke run: 10 epochs on 6000-sample subset with Adam
run: $(BIN)
	./$(BIN) train 10 64 0.001 6000 256 adam

# Test with saved model
test: $(BIN)
	./$(BIN) test model.bin

clean:
	rm -f build/*.o build/$(TARGET) model.bin

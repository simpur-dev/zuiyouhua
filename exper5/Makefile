CXX      := g++
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude
TARGET   := cnn_mnist
SRC      := src/train.cpp
OBJ      := build/train.o
BIN      := build/$(TARGET)

.PHONY: all run test clean

all: $(BIN)

$(OBJ): $(SRC) include/tensor.h include/mnist_loader.h include/layers.h include/cnn.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN): $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ -lm

# Train on a 6000-sample subset for 3 epochs (smoke run; edit args for full training).
run: $(BIN)
	./$(BIN) train 3 64 0.05 6000

# Quick test using the last saved model.bin
test: $(BIN)
	./$(BIN) test model.bin

clean:
	rm -f build/*.o build/$(TARGET) model.bin
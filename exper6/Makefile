CXX      := g++
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude
TARGET   := line_search
SRC      := src/main.cpp src/line_search.cpp
OBJ      := build/main.o build/line_search.o
BIN      := build/$(TARGET)

.PHONY: all run clean

all: $(BIN)

build/main.o: src/main.cpp include/line_search.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/line_search.o: src/line_search.cpp include/line_search.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN): $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ -lm

# Default: N=2 (classic Rosenbrock), random initial point
run: $(BIN)
	./$(BIN)

# Run with N=2 and specific initial point
run2: $(BIN)
	./$(BIN) 2 -1.0 1.0

# Run with N=4
run4: $(BIN)
	./$(BIN) 4

# Run with N=10
run10: $(BIN)
	./$(BIN) 10

clean:
	rm -f build/*.o build/$(TARGET) results.txt

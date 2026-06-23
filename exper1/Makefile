CXX = g++
CXXFLAGS = -std=c++11 -Wall -O2 -I$(INCLUDE_DIR)
INCLUDE_DIR = include
SRC_DIR = src
BUILD_DIR = build
OBJ_DIR = $(BUILD_DIR)/obj
TARGET = $(BUILD_DIR)/pso

SRC = $(wildcard $(SRC_DIR)/*.cpp)
OBJ = $(SRC:$(SRC_DIR)/%.cpp=$(OBJ_DIR)/%.o)

all: $(TARGET)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

run: $(TARGET)
	cd $(BUILD_DIR) && ./pso

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all run clean

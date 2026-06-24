# 自适应蚁群算法求解 TSP —— 实验二

CXX      := g++
CXXFLAGS := -O2 -std=c++11 -Wall
TARGET   := aco
SRCS     := main.cpp
OBJS     := $(SRCS:.cpp=.o)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(OBJS) $(TARGET)

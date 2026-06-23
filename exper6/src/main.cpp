#include "line_search.h"
#include <iostream>
#include <random>
#include <sstream>

// 主程序：解析命令行参数，生成初始点，调用线搜索最速梯度下降算法
// 用法：
//   ./line_search              # N=2，随机初始点
//   ./line_search 2 -1.0 1.0  # N=2，指定初始点 (-1.0, 1.0)
//   ./line_search 4            # N=4，随机初始点
int main(int argc, char* argv[]) {
    // --- 解析第一个参数：维度 N（默认为 2）---
    int N = 2;
    if (argc > 1) {
        std::istringstream(argv[1]) >> N;
    }
    // N 必须为正偶数（Rosenbrock 函数定义要求）
    if (N < 2 || N % 2 != 0) {
        std::cerr << "N must be a positive even integer.\n";
        return 1;
    }

    // --- 解析剩余参数：初始点 x0 ---
    // 若未提供初始点，则在 [-5, 5] 区间均匀随机生成
    std::vector<double> x0(N);
    if (argc > 2) {
        // 命令行参数数量不足，提示用户
        if (static_cast<size_t>(argc - 2) < static_cast<size_t>(N)) {
            std::cerr << "Please provide " << N << " initial values.\n";
            return 1;
        }
        // 从命令行逐个读取 N 个初始值
        for (int i = 0; i < N; ++i) {
            std::istringstream(argv[2 + i]) >> x0[i];
        }
    } else {
        // 使用均匀分布随机生成初始点
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dist(-5.0, 5.0);
        for (int i = 0; i < N; ++i) x0[i] = dist(gen);
        std::cout << "Using random initial point: ";
        for (double v : x0) std::cout << v << " ";
        std::cout << "\n";
    }

    // --- 调用线搜索最速梯度下降算法 ---
    LineSearch::minimize(x0);
    return 0;
}

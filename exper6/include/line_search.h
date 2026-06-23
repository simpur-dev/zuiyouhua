#pragma once

#include <vector>
#include <functional>

// 优化结果结构体：保存 minimize() 返回的完整求解信息
struct OptimizationResult {
    std::vector<double> x;         // 最优点 x*
    double fval;                  // 最优点处函数值 f(x*)
    int iterations;               // 主循环迭代次数
    int func_evals;               // 函数求值总次数
    int grad_evals;               // 梯度求值总次数
    bool converged;               // 是否满足收敛条件
};

class LineSearch {
public:
    // Rosenbrock 函数及其解析梯度（推导见实验报告 3.1 节）
    static double rosenbrock(const std::vector<double>& x);
    static std::vector<double> rosenbrock_grad(const std::vector<double>& x);

    // 线搜索最速梯度下降主函数
    // tol:      梯度范数收敛阈值，默认 1e-6
    // max_iter: 最大主循环迭代次数，默认 100000
    // rho:      Armijo 回溯收缩因子，取值 (0,1)，默认 0.4
    // c:        Armijo 置信参数，取值 (0,0.5)，默认 1e-4
    // alpha_max:回溯线搜索步长上界，默认 2.0
    static OptimizationResult minimize(
        const std::vector<double>& x0,
        double tol = 1e-6,
        int max_iter = 100000,
        double rho = 0.4,
        double c = 1e-4,
        double alpha_max = 2.0
    );
};

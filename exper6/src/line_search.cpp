#include "line_search.h"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <fstream>

// 计算 Rosenbrock 函数值
// f(x) = sum_{i=1}^{N/2} [100*(x_{2i-1}^2 - x_{2i})^2 + (x_{2i-1} - 1)^2]
// N 必须为偶数，每一对 (x_{2i-1}, x_{2i}) 构成一个子项
double LineSearch::rosenbrock(const std::vector<double>& x) {
    double sum = 0.0;
    int n = static_cast<int>(x.size());
    for (int i = 0; i < n / 2; ++i) {
        double t1 = x[2 * i];
        double t2 = x[2 * i + 1];
        sum += 100.0 * (t1 * t1 - t2) * (t1 * t1 - t2) + (t1 - 1.0) * (t1 - 1.0);
    }
    return sum;
}

// 计算 Rosenbrock 函数解析梯度
// 对 x_{2i-1} 求偏导: 400*x_{2i-1}*(x_{2i-1}^2 - x_{2i}) + 2*(x_{2i-1} - 1)
// 对 x_{2i}   求偏导: -200*(x_{2i-1}^2 - x_{2i})
std::vector<double> LineSearch::rosenbrock_grad(const std::vector<double>& x) {
    int n = static_cast<int>(x.size());
    std::vector<double> grad(n, 0.0);
    for (int i = 0; i < n / 2; ++i) {
        double t1 = x[2 * i];
        double t2 = x[2 * i + 1];
        grad[2 * i]     = 400.0 * t1 * (t1 * t1 - t2) + 2.0 * (t1 - 1.0);
        grad[2 * i + 1] = -200.0 * (t1 * t1 - t2);
    }
    return grad;
}

// 计算向量二范数 ||v||_2 = sqrt(sum(v_i^2))
double norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double val : v) s += val * val;
    return std::sqrt(s);
}

// 计算两个向量的点积 sum(a_i * b_i)
double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// 向量加法：a + scale * b（scale 用于实现 x + alpha * p）
std::vector<double> add(const std::vector<double>& a, const std::vector<double>& b, double scale) {
    std::vector<double> r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + scale * b[i];
    return r;
}

// 线搜索最速梯度下降主函数
// 算法流程：
//   1. 初始化 x0，计算 f(x0) 和梯度 g(x0)
//   2. 重复直到梯度范数 < tol 或达到最大迭代次数：
//      (a) 取搜索方向 p = -g（最速下降方向）
//      (b) 用回溯线搜索确定步长 alpha（满足 Armijo 条件）
//      (c) 更新 x_{k+1} = x_k + alpha * p
//      (d) 重新计算梯度
OptimizationResult LineSearch::minimize(
    const std::vector<double>& x0,
    double tol,
    int max_iter,
    double rho,
    double c,
    double alpha_max
) {
    OptimizationResult res;
    res.x = x0;
    res.converged = false;
    res.func_evals = 0;
    res.grad_evals = 0;

    // 初始化：计算初始点的函数值和梯度
    double fk = rosenbrock(res.x);
    res.func_evals += 1;
    std::vector<double> grad = rosenbrock_grad(res.x);
    res.grad_evals += 1;

    // 打开日志文件，逐行记录每次主迭代的统计信息
    std::ofstream log("results.txt");
    log << std::left << std::setw(8) << "Iter"
        << std::setw(18) << "f(x)"
        << std::setw(16) << "||grad||"
        << std::setw(12) << "alpha"
        << std::setw(10) << "func_evals"
        << std::setw(12) << "grad_evals"
        << "\n";
    log << std::string(76, '-') << "\n";

    // 主循环
    for (int iter = 0; iter < max_iter; ++iter) {
        double grad_norm = norm2(grad);

        // 记录本次迭代的统计信息
        log << std::left << std::setw(8) << iter
            << std::setw(18) << std::fixed << std::setprecision(8) << fk
            << std::setw(16) << std::scientific << std::setprecision(6) << grad_norm
            << std::setw(12) << std::fixed << std::setprecision(6) << 0.0
            << std::setw(10) << res.func_evals
            << std::setw(12) << res.grad_evals
            << "\n";

        // 检查收敛条件：梯度范数小于阈值 tol
        if (grad_norm < tol) {
            res.converged = true;
            res.iterations = iter;
            res.fval = fk;
            log << "\n[Converged] Gradient norm < " << tol << "\n";
            break;
        }

        // --- 步骤 (a): 确定搜索方向 p_k = -g_k（最速下降方向）---
        std::vector<double> pk(grad.size());
        for (size_t i = 0; i < grad.size(); ++i) pk[i] = -grad[i];

        // --- 步骤 (b): 回溯线搜索确定步长 alpha ---
        // Armijo 条件：f(x_k + alpha*p_k) <= f(x_k) + c*alpha*g_k^T*p_k
        // 其中 g_k^T*p_k = g_k^T*(-g_k) = -||g_k||^2 < 0
        double alpha = alpha_max;       // 从最大步长开始回溯
        double f0 = fk;                 // 保存当前函数值 f(x_k)
        double grad_dot_pk = dot(grad, pk);  // 即 -||grad||^2

        constexpr int max_ls_iter = 50; // 线搜索最大回溯次数，防止死循环
        for (int ls_iter = 0; ls_iter < max_ls_iter; ++ls_iter) {
            // 尝试新点 x_new = x_k + alpha * p_k
            std::vector<double> x_new = add(res.x, pk, alpha);
            double f_new = rosenbrock(x_new);
            res.func_evals += 1;

            // 检查 Armijo 条件：目标函数值充分下降
            if (f_new <= f0 + c * alpha * grad_dot_pk) {
                // 条件满足，接受该步长，更新状态
                res.x = std::move(x_new);
                fk = f_new;
                grad = rosenbrock_grad(res.x);
                res.grad_evals += 1;
                break;
            }
            // Armijo 条件不满足，将步长收缩 rho 倍后重试
            alpha *= rho;
        }

        // 记录最大迭代次数时的状态
        if (iter == max_iter - 1 || !res.converged) {
            res.iterations = iter;
            res.fval = fk;
        }
    }

    // --- 输出最终结果 ---
    log << "\n=== Final Result ===\n";
    log << "Iterations: " << res.iterations << "\n";
    log << "Function evaluations: " << res.func_evals << "\n";
    log << "Gradient evaluations: " << res.grad_evals << "\n";
    log << "Final f(x): " << std::scientific << std::setprecision(8) << res.fval << "\n";
    log << "Final x: ";
    for (double v : res.x) log << v << " ";
    log << "\n";
    log.close();

    // 打印到控制台
    std::cout << "\n=== Line Search Steepest Gradient Descent (Armijo) ===\n";
    std::cout << "Problem: Rosenbrock function (N=" << x0.size() << ")\n";
    std::cout << "Initial point: ";
    for (double v : x0) std::cout << v << " ";
    std::cout << "\n";
    std::cout << "Initial f(x): " << std::scientific << std::setprecision(8) << LineSearch::rosenbrock(x0) << "\n";
    std::cout << "Converged: " << (res.converged ? "YES" : "NO") << "\n";
    std::cout << "Iterations: " << res.iterations << "\n";
    std::cout << "Function evaluations: " << res.func_evals << "\n";
    std::cout << "Gradient evaluations: " << res.grad_evals << "\n";
    std::cout << "Final f(x): " << res.fval << "\n";
    std::cout << "Final x: ";
    for (double v : res.x) std::cout << v << " ";
    std::cout << "\n";
    std::cout << "Results saved to: results.txt\n";

    return res;
}

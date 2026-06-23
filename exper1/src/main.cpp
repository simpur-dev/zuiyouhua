#include "pso.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>

/**
 * @brief 将收敛历史保存为 CSV 文件
 *
 * CSV 格式：iteration,fitness
 * 便于后续用 Python/matplotlib 绘制收敛曲线。
 *
 * @param filename 输出文件名（不含路径，程序会在 build 目录下运行）
 * @param history  每代最优适应度构成的向量
 * @param cfg      PSO 配置（仅用于保持接口一致性）
 */
void saveCSV(const std::string& filename, const std::vector<double>& history,
             const PSOConfig& cfg)
{
    std::ofstream f(filename);
    f << "iteration,fitness\n";
    for (size_t i = 0; i < history.size(); ++i) {
        f << i << "," << std::setprecision(15) << history[i] << "\n";
    }
    f.close();
}

int main()
{
    // 公共参数：所有测试函数共享相同维度和迭代配置
    const int DIM  = 2;    // 二维搜索空间
    const int POP   = 50;   // 粒子数量：太少易陷入局部最优，太多计算开销增大
    const int ITER  = 500;  // 最大迭代次数
    const int SEED  = 42;   // 固定随机种子，保证结果可复现

    std::cout << "============================================\n";
    std::cout << "  Particle Swarm Optimization (PSO)\n";
    std::cout << "  Minimizing Griewank & Rastrigin (n=2)\n";
    std::cout << "============================================\n\n";

    // ============ Griewank 函数 ============
    {
        PSOConfig cfg;
        cfg.popSize  = POP;
        cfg.maxIter  = ITER;
        cfg.dim      = DIM;
        cfg.w        = 0.729;   // Shi & Eberhart 经典配置，保证收敛稳定性
        cfg.c1       = 1.494;   // 个体学习因子
        cfg.c2       = 1.494;   // 群体学习因子
        cfg.xMin     = -600.0;  // Griewank 函数的典型搜索范围
        cfg.xMax     = 600.0;
        cfg.vMax     = (cfg.xMax - cfg.xMin) * 0.2;  // 速度上限为搜索范围的 20%
        cfg.seed     = SEED;
        cfg.function = 1;       // 1 代表 Griewank 函数

        std::cout << "--- Function 1: Griewank (n=2) ---\n";
        std::cout << " 理论最优: f(0,0) = 0\n\n";

        PSOSolver solver(cfg);
        solver.run();

        std::cout << "\nBest solution found:\n";
        auto pos = solver.getBestPos();
        for (int i = 0; i < DIM; ++i) {
            std::cout << "  x[" << i << "] = " << std::setprecision(12) << pos[i] << "\n";
        }
        std::cout << "  f(x)   = " << std::setprecision(15) << solver.getBestFit() << "\n";
        std::cout << "\nConverged after "
                  << solver.getHistory().size() << " iterations.\n";

        // 将收敛历史写入 CSV（后续绘制收敛曲线用）
        saveCSV("griewank_convergence.csv", solver.getHistory(), cfg);
        std::cout << "Saved griewank_convergence.csv\n";
    }

    std::cout << "\n";

    // ============ Rastrigin 函数 ============
    {
        PSOConfig cfg;
        cfg.popSize  = POP;
        cfg.maxIter  = ITER;
        cfg.dim      = DIM;
        cfg.w        = 0.729;
        cfg.c1       = 1.494;
        cfg.c2       = 1.494;
        cfg.xMin     = -5.12;   // Rastrigin 函数的典型搜索范围（比 Griewank 小很多）
        cfg.xMax     = 5.12;
        cfg.vMax     = (cfg.xMax - cfg.xMin) * 0.2;
        cfg.seed     = SEED;    // 与 Griewank 使用相同种子，便于横向对比
        cfg.function = 2;       // 2 代表 Rastrigin 函数

        std::cout << "--- Function 2: Rastrigin (n=2) ---\n";
        std::cout << " 理论最优: f(0,0) = 0\n\n";

        PSOSolver solver(cfg);
        solver.run();

        std::cout << "\nBest solution found:\n";
        auto pos = solver.getBestPos();
        for (int i = 0; i < DIM; ++i) {
            std::cout << "  x[" << i << "] = " << std::setprecision(12) << pos[i] << "\n";
        }
        std::cout << "  f(x)   = " << std::setprecision(15) << solver.getBestFit() << "\n";
        std::cout << "\nConverged after "
                  << solver.getHistory().size() << " iterations.\n";

        saveCSV("rastrigin_convergence.csv", solver.getHistory(), cfg);
        std::cout << "Saved rastrigin_convergence.csv\n";
    }

    std::cout << "\n============================================\n";
    std::cout << "All experiments completed.\n";
    std::cout << "============================================\n";

    return 0;
}

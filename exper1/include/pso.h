#ifndef PSO_H
#define PSO_H

// 粒子群优化算法（PSO）
// 模拟鸟群觅食：粒子在搜索空间中飞行，通过分享信息找到最优解。
// 核心公式：v = w*v + c1*r1*(pBest-x) + c2*r2*(gBest-x)

#include <vector>
#include <random>
#include <string>

struct PSOConfig {
    int popSize;       // 粒子数量
    int maxIter;       // 最大迭代次数
    int dim;           // 搜索空间维度
    double w;          // 惯性权重（越大越倾向于探索，越小越倾向于局部精细搜索）
    double c1;         // 个体学习因子（粒子向自身历史最优学习的程度）
    double c2;         // 群体学习因子（粒子向全局最优学习的程度）
    double xMin;       // 变量下界
    double xMax;       // 变量上界
    double vMax;       // 速度上限（防止单步跨度过大导致发散）
    int seed;          // 随机种子，0 表示真随机
    int function;      // 目标函数：1=Griewank, 2=Rastrigin
};

// 单个粒子
class Particle {
public:
    std::vector<double> position;    // 当前位置
    std::vector<double> velocity;    // 当前速度
    std::vector<double> pBest;       // 该粒子历史上找到的最优位置
    double pBestFit;                // 对应的适应度值
    double fitness;                  // 当前适应度

    Particle(int dim);

    void init(const PSOConfig& cfg, std::mt19937& rng);           // 随机初始化
    void updateVelocity(const PSOConfig& cfg,
                        const std::vector<double>& gBest,
                        std::mt19937& rng);  // 更新速度
    void updatePosition(const PSOConfig& cfg);                     // 更新位置
    void evaluate(const PSOConfig& cfg);                         // 计算适应度并更新 pBest
};

// PSO 求解器
class PSOSolver {
public:
    explicit PSOSolver(const PSOConfig& cfg);
    void run();
    double getBestFit() const;
    std::vector<double> getBestPos() const;
    const std::vector<double>& getHistory() const;

    // 目标函数定义
    // Griewank: f(x) = sum(x_i^2/4000) - prod(cos(x_i/sqrt(i))) + 1
    static double griewank(const std::vector<double>& x);
    // Rastrigin: f(x) = 10*n + sum(x_i^2 - 10*cos(2πx_i))
    static double rastrigin(const std::vector<double>& x);
    static std::string functionName(int id);

private:
    PSOConfig cfg_;
    std::vector<Particle> particles_;  // 粒子群
    std::vector<double> gBest_;        // 全局最优位置
    double gBestFit_;                   // 全局最优适应度
    std::vector<double> history_;      // 每代最优值记录
    std::mt19937 rng_;                  // 随机数引擎
};

#endif // PSO_H

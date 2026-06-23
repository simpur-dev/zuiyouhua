#ifndef PSO_H
#define PSO_H

/**
 * @file pso.h
 * @brief 粒子群优化算法（PSO）类声明
 *
 * 粒子群优化算法源自对鸟群觅食行为的模拟，通过粒子在搜索空间中
 * 飞行并相互分享信息来寻找目标函数的最优解。每个粒子维护：
 *   - position：当前位置
 *   - velocity：飞行速度
 *   - pBest：个体历史最优位置
 *
 * 全局最优位置 gBest 由所有粒子共享，引导群体向最优区域收敛。
 *
 * 标准 PSO 速度更新公式：
 *   v = w * v + c1*r1*(pBest - x) + c2*r2*(gBest - x)
 * 其中 w 为惯性权重，c1/c2 为学习因子，r1/r2 为 [0,1] 随机数。
 */

#include <vector>
#include <random>
#include <string>

/** @brief PSO 算法超参数配置 */
struct PSOConfig {
    int popSize;       // 粒子数量（种群规模）
    int maxIter;       // 最大迭代次数
    int dim;           // 搜索空间维度（即变量个数）
    double w;          // 惯性权重（控制粒子保留先前速度的程度）
    double c1;         // 个体学习因子（认知系数，引导粒子向自身历史最优移动）
    double c2;         // 群体学习因子（社会系数，引导粒子向全局最优移动）
    double xMin;       // 变量下界
    double xMax;       // 变量上界
    double vMax;       // 速度上界（防止单步步长过大）
    int seed;          // 随机数种子（0 表示使用 random_device 真随机）
    int function;      // 目标函数编号：1=Griewank, 2=Rastrigin
};

/**
 * @brief 单个粒子
 *
 * 维护粒子在 n 维空间中的状态及其历史最优信息。
 * 位置越界时采用 clamp（截断）策略，速度越界时采用 clip（限幅）策略。
 */
class Particle {
public:
    std::vector<double> position;    // 当前所在位置
    std::vector<double> velocity;   // 当前飞行速度
    std::vector<double> pBest;       // 该粒子历史上到达过的最优位置
    double pBestFit;                // 对应个体最优位置的适应度值（越小越好）
    double fitness;                  // 当前适应度值

    Particle(int dim);              // 构造函数，按维度分配向量空间

    /** 在搜索空间内随机初始化粒子的位置和速度 */
    void init(const PSOConfig& cfg, std::mt19937& rng);

    /**
     * @brief 更新粒子速度
     *
     * 按标准 PSO 公式更新每个维度的速度：
     *   v_i = w * v_i + c1*r1*(pBest_i - x_i) + c2*r2*(gBest_i - x_i)
     * 然后将速度限幅到 [-vMax, vMax] 范围内。
     */
    void updateVelocity(const PSOConfig& cfg,
                        const std::vector<double>& gBest,
                        std::mt19937& rng);

    /** 根据速度更新位置，并 clamp 到 [xMin, xMax] 范围 */
    void updatePosition(const PSOConfig& cfg);

    /**
     * @brief 评估当前适应度并更新个体最优
     *
     * 根据 cfg.function 选择 Griewank 或 Rastrigin 函数计算适应度。
     * 若当前 fitness 优于 pBestFit，则用当前位置替换个体最优。
     */
    void evaluate(const PSOConfig& cfg);
};

/**
 * @brief PSO 求解器
 *
 * 管理整个粒子群，执行迭代优化，记录收敛历史。
 */
class PSOSolver {
public:
    explicit PSOSolver(const PSOConfig& cfg);
    void run();                                        // 执行完整 PSO 迭代
    double getBestFit() const;                        // 获取全局最优适应度
    std::vector<double> getBestPos() const;           // 获取全局最优位置
    const std::vector<double>& getHistory() const;   // 获取每代最优值序列

    /** Griewank 函数：f(x) = sum(x_i^2/4000) - prod(cos(x_i/sqrt(i))) + 1 */
    static double griewank(const std::vector<double>& x);

    /** Rastrigin 函数：f(x) = 10*n + sum(x_i^2 - 10*cos(2πx_i)) */
    static double rastrigin(const std::vector<double>& x);

    static std::string functionName(int id);  // 将函数编号转为名称字符串

private:
    PSOConfig cfg_;
    std::vector<Particle> particles_;  // 粒子群
    std::vector<double> gBest_;        // 全局最优位置
    double gBestFit_;                   // 全局最优适应度
    std::vector<double> history_;      // 每代最优适应度记录（用于收敛曲线）
    std::mt19937 rng_;                  // 随机数引擎
};

#endif // PSO_H

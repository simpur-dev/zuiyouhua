#include "pso.h"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <algorithm>

// ==================== Particle ====================

/**
 * @brief 构造函数
 * @param dim 搜索空间维度，同时分配 position/velocity/pBest 三个向量
 */
Particle::Particle(int dim)
    : position(dim), velocity(dim), pBest(dim),
      pBestFit(1e100), fitness(1e100)
{
}

/**
 * @brief 在 [xMin, xMax]^dim 空间内随机初始化粒子的位置和速度
 *
 * 位置：在整个搜索空间内均匀随机分布
 * 速度：在 [-vMax, vMax] 范围内均匀随机分布
 * pBest：初始指向 position（尚未评估前，个体最优即为当前位置）
 */
void Particle::init(const PSOConfig& cfg, std::mt19937& rng)
{
    std::uniform_real_distribution<double> posDist(cfg.xMin, cfg.xMax);
    std::uniform_real_distribution<double> velDist(-cfg.vMax, cfg.vMax);

    for (int i = 0; i < cfg.dim; ++i) {
        position[i] = posDist(rng);
        velocity[i] = velDist(rng);
        pBest[i] = position[i];
    }
    pBestFit = 1e100;  // 初始设为极大值，评估后会自动更新
    fitness   = 1e100;
}

/**
 * @brief 更新粒子速度
 *
 * 标准 PSO 速度更新公式分三项：
 *   1. 惯性项    w * v_i         —— 保留粒子当前飞行方向和步长
 *   2. 认知项    c1*r1*(p_i-x_i) —— 向自身历史最优方向学习
 *   3. 社会项    c2*r2*(g_i-x_i) —— 向全局最优方向学习
 *
 * 更新后对速度做限幅（clip），防止单步跨越半个搜索空间导致震荡或发散。
 */
void Particle::updateVelocity(const PSOConfig& cfg,
                              const std::vector<double>& gBest,
                              std::mt19937& rng)
{
    std::uniform_real_distribution<double> r(0.0, 1.0);

    for (int i = 0; i < cfg.dim; ++i) {
        double r1 = r(rng);
        double r2 = r(rng);
        velocity[i] = cfg.w * velocity[i]
                    + cfg.c1 * r1 * (pBest[i] - position[i])
                    + cfg.c2 * r2 * (gBest[i] - position[i]);

        if (velocity[i] > cfg.vMax)  velocity[i] =  cfg.vMax;
        if (velocity[i] < -cfg.vMax) velocity[i] = -cfg.vMax;
    }
}

/**
 * @brief 根据当前速度更新位置
 *
 * 采用 clamp（截断）策略：越界时直接截到最近边界值，
 * 而不是折返或循环。此策略实现简单且在大多数场景下足够有效。
 */
void Particle::updatePosition(const PSOConfig& cfg)
{
    for (int i = 0; i < cfg.dim; ++i) {
        position[i] += velocity[i];
        if (position[i] < cfg.xMin) position[i] = cfg.xMin;
        if (position[i] > cfg.xMax) position[i] = cfg.xMax;
    }
}

/**
 * @brief 评估粒子当前适应度并更新个体最优
 *
 * 目标是最小化：根据 cfg.function 选择对应的测试函数，
 * 计算当前 position 的函数值。若其优于个体历史最优，则同步更新
 * pBestFit 和 pBest 两个成员。
 */
void Particle::evaluate(const PSOConfig& cfg)
{
    if (cfg.function == 1) {
        fitness = PSOSolver::griewank(position);
    } else {
        fitness = PSOSolver::rastrigin(position);
    }

    if (fitness < pBestFit) {
        pBestFit = fitness;
        pBest = position;
    }
}

// ==================== PSOSolver ====================

/**
 * @brief Griewank 函数（多峰函数）
 *
 * f(x) = sum(x_i^2/4000) - prod(cos(x_i/sqrt(i))) + 1
 *
 * 特性：由二次项（单峰 bowl）与余弦周期项（大量局部极小）叠加而成。
 * 维度 n=2 时全局最小值 f(0,0) = 0。
 *
 * @param x 长度为 n 的实数向量
 * @return 函数值
 */
double PSOSolver::griewank(const std::vector<double>& x)
{
    double sum = 0.0, prod = 1.0;
    for (size_t i = 0; i < x.size(); ++i) {
        sum += x[i] * x[i] / 4000.0;
        prod *= cos(x[i] / sqrt(static_cast<double>(i + 1)));
    }
    return sum - prod + 1.0;
}

/**
 * @brief Rastrigin 函数（高度多峰函数）
 *
 * f(x) = A*n + sum(x_i^2 - A*cos(2πx_i)),  A = 10
 *
 * 特性：大量以 2π 为周期的余弦振荡叠加，形成密集的局部极小点盆地区域。
 * 维度 n=2 时全局最小值 f(0,0) = 0。
 *
 * @param x 长度为 n 的实数向量
 * @return 函数值
 */
double PSOSolver::rastrigin(const std::vector<double>& x)
{
    double A = 10.0;
    double result = A * static_cast<double>(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        result += x[i] * x[i] - A * cos(2.0 * M_PI * x[i]);
    }
    return result;
}

/** 将函数编号映射为可读名称字符串 */
std::string PSOSolver::functionName(int id)
{
    return (id == 1) ? "Griewank" : "Rastrigin";
}

/**
 * @brief PSO 求解器构造函数
 *
 * 完成以下初始化工作：
 *   1. 根据 seed 初始化随机数引擎（固定种子保证可复现性）
 *   2. 按 popSize 数量预分配粒子对象
 *
 * @param cfg PSO 超参数配置
 */
PSOSolver::PSOSolver(const PSOConfig& cfg)
    : cfg_(cfg), gBest_(cfg.dim), gBestFit_(1e100), history_()
{
    if (cfg.seed != 0) {
        rng_.seed(static_cast<uint32_t>(cfg.seed));
    } else {
        std::random_device rd;
        rng_.seed(rd());
    }

    particles_.reserve(cfg.popSize);
    for (int i = 0; i < cfg.popSize; ++i) {
        particles_.emplace_back(cfg.dim);
    }
}

/**
 * @brief 执行完整的 PSO 迭代优化
 *
 * 流程：
 *   1. 初始化所有粒子的位置、速度，并完成首次评估
 *   2. 将全局最优 gBest 初始化为第一个粒子的个体最优
 *   3. 主循环（迭代 maxIter 次）：
 *        a. 遍历所有粒子，比较个体最优与当前全局最优，更新 gBest
 *        b. 将全局最优值记录到 history_（用于绘制收敛曲线）
 *        c. 每 50 代打印一次当前最优解信息（进度跟踪）
 *        d. 对每个粒子执行：速度更新 → 位置更新 → 适应度评估
 *
 * PSO 优点：无需梯度信息，适合不可导或多峰的复杂优化问题。
 */
void PSOSolver::run()
{
    // 初始化所有粒子
    for (auto& p : particles_) {
        p.init(cfg_, rng_);
        p.evaluate(cfg_);
    }

    // 全局最优初始化为第一个粒子
    gBest_     = particles_[0].pBest;
    gBestFit_  = particles_[0].pBestFit;

    for (int iter = 0; iter < cfg_.maxIter; ++iter) {
        // 更新全局最优
        for (auto& p : particles_) {
            if (p.pBestFit < gBestFit_) {
                gBestFit_ = p.pBestFit;
                gBest_    = p.pBest;
            }
        }
        history_.push_back(gBestFit_);

        // 每 50 代打印一次进度
        if (iter % 50 == 0) {
            std::cout << "Iter " << std::setw(4) << iter
                      << " | Best: " << std::setw(14) << std::setprecision(8) << gBestFit_
                      << " | Pos: [";
            for (int i = 0; i < cfg_.dim; ++i) {
                std::cout << std::setw(10) << std::setprecision(6) << gBest_[i];
                if (i < cfg_.dim - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;
        }

        // 更新速度和位置
        for (auto& p : particles_) {
            p.updateVelocity(cfg_, gBest_, rng_);
            p.updatePosition(cfg_);
            p.evaluate(cfg_);
        }
    }
}

double PSOSolver::getBestFit() const { return gBestFit_; }
std::vector<double> PSOSolver::getBestPos() const { return gBest_; }
const std::vector<double>& PSOSolver::getHistory() const { return history_; }

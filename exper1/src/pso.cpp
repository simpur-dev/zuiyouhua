#include "pso.h"
#include <cmath>
#include <iostream>
#include <iomanip>
#include <algorithm>

Particle::Particle(int dim)
    : position(dim), velocity(dim), pBest(dim),
      pBestFit(1e100), fitness(1e100)
{
}

// 随机初始化位置和速度。pBest 初始指向 position，
// 等首次 evaluate 之后再比较是否需要更新。
void Particle::init(const PSOConfig& cfg, std::mt19937& rng)
{
    std::uniform_real_distribution<double> posDist(cfg.xMin, cfg.xMax);
    std::uniform_real_distribution<double> velDist(-cfg.vMax, cfg.vMax);

    for (int i = 0; i < cfg.dim; ++i) {
        position[i] = posDist(rng);
        velocity[i] = velDist(rng);
        pBest[i] = position[i];
    }
    pBestFit = 1e100;
    fitness   = 1e100;
}

// 速度更新三要素：
//   惯性项  w*v     -- 保留原来的方向
//   认知项  c1*r1*(pBest-x) -- 向自身最优靠近
//   社会项  c2*r2*(gBest-x) -- 向全局最优靠近
// 更新后限幅，防止速度爆炸。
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

// 位置 += 速度。越界时直接截到边界。
void Particle::updatePosition(const PSOConfig& cfg)
{
    for (int i = 0; i < cfg.dim; ++i) {
        position[i] += velocity[i];
        if (position[i] < cfg.xMin) position[i] = cfg.xMin;
        if (position[i] > cfg.xMax) position[i] = cfg.xMax;
    }
}

// 计算当前适应度，若优于 pBestFit 则更新个体最优。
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

// Griewank 函数
// 由二次项和余弦项叠加而成，全局最优在原点 f(0)=0。
double PSOSolver::griewank(const std::vector<double>& x)
{
    double sum = 0.0, prod = 1.0;
    for (size_t i = 0; i < x.size(); ++i) {
        sum += x[i] * x[i] / 4000.0;
        prod *= cos(x[i] / sqrt(static_cast<double>(i + 1)));
    }
    return sum - prod + 1.0;
}

// Rastrigin 函数
// 大量以 2π 为周期的余弦波叠加，形成密集局部极小。
// 全局最优在原点 f(0)=0。
double PSOSolver::rastrigin(const std::vector<double>& x)
{
    double A = 10.0;
    double result = A * static_cast<double>(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        result += x[i] * x[i] - A * cos(2.0 * M_PI * x[i]);
    }
    return result;
}

std::string PSOSolver::functionName(int id)
{
    return (id == 1) ? "Griewank" : "Rastrigin";
}

// 初始化随机数引擎（固定种子保证可复现），并创建粒子群。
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

// 主循环：
//   1. 初始化所有粒子
//   2. 每轮：更新全局最优 -> 记录历史 -> 每 50 代打印进度
//   3. 每轮：对所有粒子执行速度更新 -> 位置更新 -> 适应度评估
void PSOSolver::run()
{
    for (auto& p : particles_) {
        p.init(cfg_, rng_);
        p.evaluate(cfg_);
    }

    gBest_     = particles_[0].pBest;
    gBestFit_  = particles_[0].pBestFit;

    for (int iter = 0; iter < cfg_.maxIter; ++iter) {
        for (auto& p : particles_) {
            if (p.pBestFit < gBestFit_) {
                gBestFit_ = p.pBestFit;
                gBest_    = p.pBest;
            }
        }
        history_.push_back(gBestFit_);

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

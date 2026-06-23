#include "ga.h"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <climits>

// ============================================================================
// 图结构定义
//
// 节点编号: 1~17（共 17 个节点，分为 6 层）
// 边权矩阵: WEIGHT[from][to]，9999 表示无边（不可达）
//
// 分层结构:
//
//   层0: [1]
//         |
//   层1: [2, 3]
//         |
//   层2: [4, 5, 6]
//         |
//   层3: [7, 8, 9]
//         |
//   层4: [10, 11, 12]
//         |
//   层5: [13, 14, 15, 16, 17]
//
// LAYER[node]:  节点所属层号（1-based 节点编号 → 0-based 层号）
// LAYER_START: 各层在 LAYER_POOL 中的起始偏移
// LAYER_COUNT: 各层的节点数量
// ============================================================================
static const int N = 17;
static const int WEIGHT[N + 1][N + 1] =  {
{9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999},{0,9999,9999,5,4,9999,9999,9999,9999,9999,9999,9999,4,9999,9999,9999,3},{9999,0,9999,9999,9999,9999,9999,9999,9999,9999,2,9999,9999,9999,7,9999,6},{9999,9999,0,9999,6,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,2},{5,9999,9999,0,9999,9999,9999,9999,4,9999,9999,9999,9999,9999,2,9999,4},{4,9999,6,9999,0,9999,4,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999},{9999,9999,9999,9999,9999,0,4,9999,9999,9999,9999,9999,3,5,9999,9999,9999},{9999,9999,9999,9999,4,4,0,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999},{9999,9999,9999,9999,9999,9999,9999,0,9999,9999,9999,9999,4,9999,9999,9999,9999},{9999,9999,9999,4,9999,9999,9999,9999,0,4,9999,9999,9999,1,2,9999,9999},{9999,9999,9999,9999,9999,9999,9999,9999,4,0,8,2,9999,2,9999,9999,9999},{9999,2,9999,9999,9999,9999,9999,9999,9999,8,0,9999,9999,9999,5,3,9999},{9999,9999,9999,9999,9999,9999,9999,9999,9999,2,9999,0,9999,4,9999,3,9999},{4,9999,9999,2,9999,3,9999,4,9999,9999,9999,9999,0,4,9999,9999,9999},{9999,9999,9999,9999,9999,5,9999,9999,1,2,9999,4,4,0,9999,9999,9999},{9999,7,9999,2,9999,9999,9999,9999,2,9999,5,9999,9999,9999,0,9999,9999},{9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,3,3,9999,9999,9999,0,9999},{3,6,2,4,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,9999,0}
};
static const int LAYER[N + 1] = {0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5};
static const int LAYER_COUNT[6] = {1, 2, 3, 3, 3, 5};
// LAYER_POOL: 所有节点按层顺序排列的数组
static const int LAYER_POOL[17] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
// LAYER_START: 各层在 LAYER_POOL 中的起始下标
static const int LAYER_START[6] = {0, 1, 3, 6, 9, 12};
static const int CHROM_LEN = 6;  // 染色体长度 = 层数（每层选一个节点）
static const int INF = 9999;    // 无穷大（表示无边）

// ============================================================================
// getNode: 根据层号和层内偏移量获取实际节点编号
//
// 参数:
//   layer: 层号 [0, 5]
//   value: 该层内的偏移量 [0, LAYER_COUNT[layer]-1]
// 返回值: 节点编号 [1, 17]
// ============================================================================
inline int getNode(int layer, int value) {
    return LAYER_POOL[LAYER_START[layer] + value];
}

// ============================================================================
// 构造函数
// ============================================================================
GeneticAlgorithm::GeneticAlgorithm(const GAConfig& cfg)
    : cfg_(cfg), best_(CHROM_LEN), bestFit_(INT_MAX)
{
    if (cfg_.seed != 0) rng_.seed(cfg_.seed);
    else { std::random_device rd; rng_.seed(rd()); }
}

// ============================================================================
// pathCost: 计算染色体的适应度（路径总权值）
//
// 步骤:
//   1. 将染色体解码为节点路径
//   2. 累加相邻节点间的边权
//   3. 若任意边不存在（INF），返回 INF（不可行解）
// ============================================================================
int GeneticAlgorithm::pathCost(const std::vector<int>& chrom) const
{
    int path[CHROM_LEN];
    for (int i = 0; i < CHROM_LEN; ++i) path[i] = getNode(i, chrom[i]);
    int cost = 0;
    for (int i = 0; i < CHROM_LEN - 1; ++i) {
        int w = WEIGHT[path[i]][path[i + 1]];
        if (w >= INF) return INF;  // 非法边：路径不通
        cost += w;
    }
    return cost;
}

// ============================================================================
// decode: 将染色体解码为节点编号路径
//   输入: [层内偏移量...]  例如 [0,1,0,1,0,2]
//   输出: [节点编号...]    例如 [1,3,4,8,12,17]
// ============================================================================
std::vector<int> GeneticAlgorithm::decode(const std::vector<int>& chrom) const
{
    std::vector<int> path(CHROM_LEN);
    for (int i = 0; i < CHROM_LEN; ++i) path[i] = getNode(i, chrom[i]);
    return path;
}

// ============================================================================
// initPopulation: 初始化种群
//
// 对每一层 j，随机生成 [0, LAYER_COUNT[j]-1] 范围内的偏移量，
// 保证生成的个体一定是合法的分层路径。
// ============================================================================
void GeneticAlgorithm::initPopulation()
{
    population_.clear();
    for (int i = 0; i < cfg_.popSize; ++i) {
        std::vector<int> ind(CHROM_LEN);
        for (int j = 0; j < CHROM_LEN; ++j) {
            std::uniform_int_distribution<int> dist(0, LAYER_COUNT[j] - 1);
            ind[j] = dist(rng_);
        }
        population_.push_back(ind);
    }
}

// ============================================================================
// select: 选择算子（截断选择 + 轮盘赌混合）
//
// 步骤:
//   1. 计算所有个体的适应度并按升序排序（越小越优）
//   2. 以轮盘赌方式从排序后的种群中选择个体
//      （越靠前的个体适应度越好，被选中的概率越大）
// ============================================================================
void GeneticAlgorithm::select()
{
    // (适应度, 染色体) 对，按适应度升序排序
    std::vector<std::pair<int, std::vector<int>>> pool;
    pool.reserve(cfg_.popSize);
    for (int i = 0; i < cfg_.popSize; ++i)
        pool.emplace_back(pathCost(population_[i]), population_[i]);
    std::sort(pool.begin(), pool.end(),
              [](const std::pair<int, std::vector<int>>& a, const std::pair<int, std::vector<int>>& b) { return a.first < b.first; });

    // 轮盘赌选择（基于排序索引，越靠前选中概率越大）
    std::uniform_real_distribution<double> r(0.0, cfg_.popSize);
    std::vector<std::vector<int>> newPop;
    for (int i = 0; i < cfg_.popSize; ++i) {
        int idx = static_cast<int>(r(rng_));
        idx = std::max(0, std::min(idx, cfg_.popSize - 1));
        newPop.push_back(pool[idx].second);
    }
    population_ = newPop;
}

// ============================================================================
// crossover: 交叉算子（单点交叉）
//
// 步骤:
//   1. 遍历种群两两配对
//   2. 以 crossRate 概率进行交叉，否则直接复制
//   3. 交叉方式: 随机选择一个交叉点，交换该位置的基因
//   4. 若种群大小不足 popSize，用随机个体补足
// ============================================================================
void GeneticAlgorithm::crossover()
{
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::vector<std::vector<int>> newPop;
    for (int i = 0; i < cfg_.popSize; i += 2) {
        if (i + 1 >= cfg_.popSize) { newPop.push_back(population_[i]); break; }
        if (prob(rng_) < cfg_.crossRate) {
            // 单点交叉: 随机选择一个位置，交换两个染色体的该位置基因
            std::vector<int> c1 = population_[i], c2 = population_[i + 1];
            std::uniform_int_distribution<int> posDist(0, CHROM_LEN - 1);
            int pos = posDist(rng_);
            std::swap(c1[pos], c2[pos]);
            newPop.push_back(c1); newPop.push_back(c2);
        } else {
            // 不交叉，直接进入下一代
            newPop.push_back(population_[i]); newPop.push_back(population_[i + 1]);
        }
    }
    population_ = newPop;
    // 补足到 popSize
    while ((int)population_.size() < cfg_.popSize)
        population_.push_back(population_[rng_() % population_.size()]);
    if ((int)population_.size() > cfg_.popSize) population_.resize(cfg_.popSize);
}

// ============================================================================
// mutate: 变异算子（随机扰动）
//
// 对种群中每个个体:
//   以 mutRate 概率选择一个基因位，用该层的另一个随机偏移量替换。
//   （变异后仍是合法解，因为层内偏移量范围不变）
// ============================================================================
void GeneticAlgorithm::mutate()
{
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    for (auto& ind : population_) {
        if (prob(rng_) < cfg_.mutRate) {
            // 随机选择一个位置进行变异
            std::uniform_int_distribution<int> posDist(0, CHROM_LEN - 1);
            int pos = posDist(rng_);
            // 在该位置的有效范围内随机生成一个新值
            std::uniform_int_distribution<int> valDist(0, LAYER_COUNT[pos] - 1);
            ind[pos] = valDist(rng_);
        }
    }
}

// ============================================================================
// run: 遗传算法主循环
//
// 流程:
//   1. 初始化种群
//   2. 迭代 maxGen 代，每代依次执行:
//      - 评估所有个体，记录最优解
//      - 记录收敛历史
//      - 选择 -> 交叉 -> 变异
// ============================================================================
void GeneticAlgorithm::run()
{
    initPopulation();
    for (int gen = 0; gen < cfg_.maxGen; ++gen) {
        // 评估所有个体，更新全局最优
        for (int i = 0; i < cfg_.popSize; ++i) {
            int c = pathCost(population_[i]);
            if (c < bestFit_) { bestFit_ = c; best_ = population_[i]; }
        }
        history_.push_back(bestFit_);
        if (gen % 100 == 0)
            std::cout << "Gen " << std::setw(4) << gen << " | Best: " << bestFit_ << std::endl;
        select(); crossover(); mutate();
    }
}

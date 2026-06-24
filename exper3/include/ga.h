#ifndef GA_H
#define GA_H

#include <vector>
#include <random>
#include <climits>

// 问题: 在 17 城市图中找一条恰好 10 城的最短路径
//   - 相邻城市之间必须有边 (权值非 MAX)
//   - 起点和终点不固定
//   - 目标: 最小化路径总边权
//
// 编码 (置换编码): 染色体是 1~17 的全排列
//   - 长度 17, 任何连续 10 个位置都能取出一条路径
//   - 适应度 = 8 种 10 城组合中权值最小者 (越小越好)
struct GAConfig {
    int popSize;       // 种群大小
    double crossRate;  // 交叉概率
    double mutRate;    // 变异概率
    int maxGen;        // 最大代数
    unsigned int seed; // 随机种子, 0 表示用真随机

    GAConfig(int pop = 200, double pc = 0.85, double pm = 0.1,
             int gen = 1000, unsigned int s = 42)
        : popSize(pop), crossRate(pc), mutRate(pm),
          maxGen(gen), seed(s) {}
};

class GeneticAlgorithm {
public:
    explicit GeneticAlgorithm(const GAConfig& cfg);
    void run();

    // 历史最优染色体 (全排列)
    const std::vector<int>& bestIndividual() const { return best_; }
    // 历史最优适应度 (最短 10 城路径总权)
    int bestFitness() const { return bestFit_; }
    // 收敛历史 (每代最优适应度)
    const std::vector<int>& progress() const { return history_; }
    // 把最优染色体解码成最优 10 城路径
    std::vector<int> bestPath() const;

    // 连续 10 城 (从 start 开始) 的代价. 非法边/重复节点返回 INF
    int pathCostAt(const std::vector<int>& chrom, int start) const;
    // 该段路径是否所有边都连通
    bool isPathValid(const std::vector<int>& chrom, int start) const;

private:
    void initPopulation();           // 初始化种群
    int  pathCost(const std::vector<int>& chrom) const;  // 适应度
    void select();                   // 锦标赛选择
    void crossover();                // 固定概率 PMX 交叉
    void mutate();                   // 固定概率交换变异
    void adaptiveCrossover(int gen, double fmin, double favg, double denom);
    void adaptiveMutate(int gen, double fmin, double favg, double denom);

    GAConfig cfg_;
    std::vector<std::vector<int>> population_; // 当前种群
    std::vector<int> best_;                    // 历史最优染色体
    int bestFit_;                              // 历史最优适应度
    std::vector<int> history_;                 // 每代最优适应度
    std::mt19937 rng_;
};

#endif

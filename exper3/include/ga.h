#ifndef GA_H
#define GA_H

#include <vector>
#include <random>
#include <climits>

// ============================================================================
// GAConfig: 遗传算法参数配置
//
// popSize:   种群大小（每代中个体的数量），越大搜索越充分但越慢
// crossRate: 交叉概率，两个父代进行交叉操作的概率（通常 0.6~0.9）
// mutRate:   变异概率，个体发生基因突变的概率（通常 0.01~0.1）
// maxGen:    最大代数，算法迭代的总次数
// seed:      随机数种子，为 0 时使用随机设备生成
// ============================================================================
struct GAConfig {
    int popSize;       // 种群大小
    double crossRate;  // 交叉概率
    double mutRate;   // 变异概率
    int maxGen;        // 最大代数
    unsigned int seed; // 随机种子（0 表示随机）

    GAConfig(int pop = 100, double pc = 0.8, double pm = 0.1,
             int gen = 1000, unsigned int s = 0)
        : popSize(pop), crossRate(pc), mutRate(pm),
          maxGen(gen), seed(s) {}
};

// ============================================================================
// GeneticAlgorithm: 遗传算法求解最短路径
//
// 问题描述:
//   在一个分层有向图中，从起点（第0层）到终点（第5层）寻找一条路径，
//   使经过的边权之和最小。
//
// 编码方式:
//   染色体为一个长度为 6 的整数数组，每位代表该层的节点序号（0-based）。
//   解码后得到实际节点编号。例如 [0,1,0,1,0,2] 解码为 1->3->4->8->12->17。
//
// 适应度函数:
//   f(chrom) = 路径总权值（越小越优）。若路径中存在非法边（权值为 INF），
//   则适应度为 INF，表示不可行解。
//
// 算法流程:
//   run() -> initPopulation() -> (评估+选择+交叉+变异) × maxGen
// ============================================================================
class GeneticAlgorithm {
public:
    explicit GeneticAlgorithm(const GAConfig& cfg);
    void run();

    const std::vector<int>& bestIndividual() const { return best_; }
    int bestFitness() const { return bestFit_; }
    const std::vector<double>& progress() const { return history_; }

    // 将染色体（层的偏移量数组）解码为实际节点编号数组
    // 输入: [层内偏移量...]  例如 [0,1,0,1,0,2]
    // 输出: [节点编号...]    例如 [1,3,4,8,12,17]
    std::vector<int> decode(const std::vector<int>& chrom) const;

private:
    // 初始化种群: 随机生成 popSize 个合法染色体
    void initPopulation();

    // 适应度计算: 将染色体解码为路径，查邻接矩阵求总权值
    //   若路径中存在非法边（INF），返回 INF 表示不可行
    int pathCost(const std::vector<int>& chrom) const;

    // 选择算子: 将种群按适应度排序，通过截断选择保留较优个体
    void select();

    // 交叉算子: 随机配对种群个体，以 crossRate 概率进行单点交叉
    void crossover();

    // 变异算子: 以 mutRate 概率对染色体的随机一位进行随机扰动
    void mutate();

    GAConfig cfg_;
    std::vector<std::vector<int>> population_; // 当前种群
    std::vector<int> best_;                    // 历史上找到的最优染色体
    int bestFit_;                              // 历史上最优适应度
    std::vector<double> history_;             // 每代最优适应度（用于收敛曲线）
    std::mt19937 rng_;                         // 随机数生成器
};

#endif

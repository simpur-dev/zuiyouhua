#include "ga.h"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <cmath>

// 自适应参数 (Srinivas & Patnaik 1994)
// 适应度越好 -> pc/pm 越低 (保护精英)
// 适应度越差 -> pc/pm 越高 (激励探索)
static const double K_C_HIGH = 0.9;   // 较差父代的交叉率
static const double K_C_LOW  = 0.6;   // 较优父代的交叉率下限
static const double K_M_HIGH = 0.5;   // 较差个体的变异率
static const double K_M_LOW  = 0.05;  // 较优个体的变异率下限

// 17 城市无权图, 索引 1~17, MAX 表示无边
static const int N = 17;
static const int MAX = INT_MAX;
static const int INF = INT_MAX;

static const int WEIGHT[N + 1][N + 1] = {
    {0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0  },
    {0,   0,   MAX, MAX, 5,   4,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, 4,   MAX, MAX, MAX, 3  },
    {0,   MAX, 0,   3,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, 2,   MAX, MAX, MAX, 7,   MAX, 6  },
    {0,   MAX, 3,   0,   MAX, 6,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, 2  },
    {0,   5,   MAX, MAX, 0,   MAX, MAX, MAX, MAX, 4,   MAX, MAX, MAX, MAX, MAX, 2,   MAX, 4  },
    {0,   4,   MAX, 6,   MAX, 0,   MAX, 4,   3,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX},
    {0,   MAX, MAX, MAX, MAX, MAX, 0,   4,   MAX, MAX, MAX, MAX, MAX, 3,   5,   MAX, MAX, MAX},
    {0,   MAX, MAX, MAX, MAX, 4,   4,   0,   3,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX},
    {0,   MAX, MAX, MAX, MAX, 3,   MAX, 3,   0,   MAX, MAX, MAX, MAX, 4,   MAX, MAX, MAX, MAX},
    {0,   MAX, MAX, MAX, 4,   MAX, MAX, MAX, MAX, 0,   4,   MAX, MAX, MAX, 1,   2,   MAX, MAX},
    {0,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, 4,   0,   8,   2,   MAX, 2,   MAX, MAX, MAX},
    {0,   MAX, 2,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, 8,   0,   MAX, MAX, MAX, 5,   3,   MAX},
    {0,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, 2,   MAX, 0,   MAX, 4,   MAX, 3,   MAX},
    {0,   4,   MAX, MAX, 2,   MAX, 3,   MAX, 4,   MAX, MAX, MAX, MAX, 0,   4,   MAX, MAX, MAX},
    {0,   MAX, MAX, MAX, MAX, MAX, 5,   MAX, MAX, 1,   2,   MAX, 4,   4,   0,   MAX, MAX, MAX},
    {0,   MAX, 7,   MAX, 2,   MAX, MAX, MAX, MAX, 2,   MAX, 5,   MAX, MAX, MAX, 0,   MAX, MAX},
    {0,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, 3,   3,   MAX, MAX, MAX, 0,   MAX},
    {0,   3,   6,   2,   4,   MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, MAX, 0  }
};

// ---------------------------------------------------------------------------
// 构造函数
// ---------------------------------------------------------------------------
GeneticAlgorithm::GeneticAlgorithm(const GAConfig& cfg) : cfg_(cfg), bestFit_(INF) {
    if (cfg.seed == 0) {
        std::random_device rd;
        rng_.seed(rd());
    } else {
        rng_.seed(cfg.seed);
    }
}

// ---------------------------------------------------------------------------
// 主循环
// ---------------------------------------------------------------------------
void GeneticAlgorithm::run() {
    initPopulation();

    for (int gen = 0; gen < cfg_.maxGen; ++gen) {
        // 评估当代
        std::vector<int> fitness(cfg_.popSize);
        for (int i = 0; i < cfg_.popSize; ++i) {
            fitness[i] = pathCost(population_[i]);
        }

        // 统计: 最优/平均 (只对合法个体)
        int genBestIdx = std::min_element(fitness.begin(), fitness.end()) - fitness.begin();
        int genBestFit = fitness[genBestIdx];
        long long sum = 0; int validCnt = 0;
        for (int f : fitness) {
            if (f < INF) { sum += f; validCnt++; }
        }
        double avg = validCnt > 0 ? (double)sum / validCnt : (double)INF;
        double fmin = (double)genBestFit;
        double denom = std::max(1.0, avg - fmin);

        // 记录当代精英
        std::vector<int> elite = population_[genBestIdx];
        int eliteFit = genBestFit;
        if (eliteFit < bestFit_) {
            bestFit_ = eliteFit;
            best_ = elite;
        }
        history_.push_back(bestFit_);

        select();
        adaptiveCrossover(gen, fmin, avg, denom);
        adaptiveMutate(gen, fmin, avg, denom);

        // 精英保留: 把当代最优覆盖回去, 防止被破坏
        if (!elite.empty() && eliteFit < INF) {
            int worstFit = -1, worstIdx = 0;
            for (int i = 0; i < cfg_.popSize; ++i) {
                int f = pathCost(population_[i]);
                if (f > worstFit) { worstFit = f; worstIdx = i; }
            }
            if (eliteFit < worstFit) {
                population_[worstIdx] = elite;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 初始化种群
//   75% 贪心随机游走 (前缀连通, 起点随机) + 25% 纯随机
// ---------------------------------------------------------------------------
void GeneticAlgorithm::initPopulation() {
    population_.resize(cfg_.popSize);
    std::vector<int> base = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};

    auto greedyPerm = [&](int start, std::mt19937& r) {
        std::vector<int> perm;
        std::vector<bool> used(N + 1, false);
        perm.push_back(start);
        used[start] = true;

        // 从 start 出发, 每次随机选一个相邻的未访问节点
        std::vector<int> candidates;
        for (int j = 1; j <= N; ++j)
            if (WEIGHT[start][j] != MAX && j != start) candidates.push_back(j);
        while ((int)perm.size() < N && !candidates.empty()) {
            int nxt = candidates[std::uniform_int_distribution<int>(0, (int)candidates.size() - 1)(r)];
            perm.push_back(nxt);
            used[nxt] = true;
            candidates.clear();
            for (int j = 1; j <= N; ++j)
                if (!used[j] && WEIGHT[nxt][j] != MAX) candidates.push_back(j);
        }
        // 走不通时把剩下节点补到末尾
        for (int j = 1; j <= N; ++j)
            if (!used[j]) perm.push_back(j);
        return perm;
    };

    int greedyCount = cfg_.popSize * 3 / 4;
    for (int i = 0; i < cfg_.popSize; ++i) {
        if (i < greedyCount) {
            int start = std::uniform_int_distribution<int>(1, N)(rng_);
            population_[i] = greedyPerm(start, rng_);
        } else {
            population_[i] = base;
            std::shuffle(population_[i].begin() + 1, population_[i].end(), rng_);
        }
    }
}

// ---------------------------------------------------------------------------
// 路径合法性
// ---------------------------------------------------------------------------
bool GeneticAlgorithm::isPathValid(const std::vector<int>& chrom, int start) const {
    for (int k = 0; k < 9; ++k) {
        if (WEIGHT[chrom[start + k]][chrom[start + k + 1]] == MAX) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 连续 10 城 (从 start 开始) 的总边权
//   10 城必须互不重复, 否则返回 INF
// ---------------------------------------------------------------------------
int GeneticAlgorithm::pathCostAt(const std::vector<int>& chrom, int start) const {
    // 重复检查 (PMX + 变异可能产生重复元素)
    bool seen[18] = {false};
    for (int k = 0; k < 10; ++k) {
        int node = chrom[start + k];
        if (node < 1 || node > N || seen[node]) return INF;
        seen[node] = true;
    }
    int cost = 0;
    for (int k = 0; k < 9; ++k) {
        int w = WEIGHT[chrom[start + k]][chrom[start + k + 1]];
        if (w == MAX) return INF;
        cost += w;
    }
    return cost;
}

// ---------------------------------------------------------------------------
// 适应度: 8 种 10 城组合中最小代价
// ---------------------------------------------------------------------------
int GeneticAlgorithm::pathCost(const std::vector<int>& chrom) const {
    int best = INF;
    for (int start = 0; start <= 7; ++start) {
        int c = pathCostAt(chrom, start);
        if (c < best) best = c;
    }
    return best;
}

// ---------------------------------------------------------------------------
// 锦标赛选择 (k=3)
// ---------------------------------------------------------------------------
void GeneticAlgorithm::select() {
    std::vector<std::vector<int>> newPop(cfg_.popSize);
    std::uniform_int_distribution<int> dist(0, cfg_.popSize - 1);
    const int k = 3;

    for (int i = 0; i < cfg_.popSize; ++i) {
        int bestIdx = dist(rng_);
        int bestFit = pathCost(population_[bestIdx]);
        for (int t = 1; t < k; ++t) {
            int idx = dist(rng_);
            int fit = pathCost(population_[idx]);
            if (fit < bestFit) { bestFit = fit; bestIdx = idx; }
        }
        newPop[i] = population_[bestIdx];
    }
    population_ = std::move(newPop);
}

// ---------------------------------------------------------------------------
// PMX (部分映射交叉): 随机取一段 [a, b] 直接互换, 段外冲突用映射解决
// ---------------------------------------------------------------------------
static void pmx(const std::vector<int>& p1, const std::vector<int>& p2,
                std::vector<int>& c1, std::vector<int>& c2, std::mt19937& rng) {
    std::uniform_int_distribution<int> posDist(0, N - 1);
    int a = posDist(rng);
    int b = posDist(rng);
    if (a > b) std::swap(a, b);

    c1.assign(N, -1);
    c2.assign(N, -1);

    // 中间段互换
    for (int i = a; i <= b; ++i) {
        c1[i] = p2[i];
        c2[i] = p1[i];
    }

    // 段外: 若父代值已在对方子代的中间段里, 沿映射链找替代
    auto fill = [&](const std::vector<int>& pMid, const std::vector<int>& pOther,
                    std::vector<int>& child, int pos) {
        int v = pOther[pos];
        int guard = 0;
        while (++guard <= N) {
            bool conflict = false;
            for (int j = a; j <= b; ++j) {
                if (child[j] == v) { conflict = true; break; }
            }
            if (!conflict) break;
            for (int j = 0; j < N; ++j) {
                if (pMid[j] == v) { v = pOther[j]; break; }
            }
        }
        child[pos] = v;
    };

    for (int i = 0; i < N; ++i) {
        if (i >= a && i <= b) continue;
        fill(p2, p1, c1, i);
        fill(p1, p2, c2, i);
    }
}

// ---------------------------------------------------------------------------
// 固定概率交叉
// ---------------------------------------------------------------------------
void GeneticAlgorithm::crossover() {
    std::uniform_real_distribution<double> rate(0.0, 1.0);
    std::vector<std::vector<int>> newPop;
    newPop.reserve(cfg_.popSize);

    for (int i = 0; i + 1 < cfg_.popSize; i += 2) {
        if (rate(rng_) < cfg_.crossRate) {
            std::vector<int> c1, c2;
            pmx(population_[i], population_[i + 1], c1, c2, rng_);
            newPop.push_back(std::move(c1));
            newPop.push_back(std::move(c2));
        } else {
            newPop.push_back(population_[i]);
            newPop.push_back(population_[i + 1]);
        }
    }
    if (cfg_.popSize % 2 == 1) {
        newPop.push_back(population_.back());
    }
    population_ = std::move(newPop);
}

// ---------------------------------------------------------------------------
// 自适应交叉
//   pc = K_C_HIGH,                                 f' <  favg
//        K_C_LOW + (K_C_HIGH-K_C_LOW)*ratio,       f' >= favg
//   ratio = (favg - f') / (favg - fmin), f' 为父代中较优者的适应度
// ---------------------------------------------------------------------------
void GeneticAlgorithm::adaptiveCrossover(int /*gen*/, double fmin, double favg, double /*denom*/) {
    std::uniform_real_distribution<double> rate(0.0, 1.0);
    std::vector<std::vector<int>> newPop;
    newPop.reserve(cfg_.popSize);

    for (int i = 0; i + 1 < cfg_.popSize; i += 2) {
        int f1 = pathCost(population_[i]);
        int f2 = pathCost(population_[i + 1]);
        int fBetter = std::min(f1, f2);

        double pc;
        if (fBetter >= INF / 2 || fBetter < favg) {
            pc = K_C_HIGH;
        } else {
            double ratio = (favg - fBetter) / std::max(1.0, favg - fmin);
            pc = K_C_LOW + (K_C_HIGH - K_C_LOW) * ratio;
        }

        if (rate(rng_) < pc) {
            std::vector<int> c1, c2;
            pmx(population_[i], population_[i + 1], c1, c2, rng_);
            newPop.push_back(std::move(c1));
            newPop.push_back(std::move(c2));
        } else {
            newPop.push_back(population_[i]);
            newPop.push_back(population_[i + 1]);
        }
    }
    if (cfg_.popSize % 2 == 1) {
        newPop.push_back(population_.back());
    }
    population_ = std::move(newPop);
}

// ---------------------------------------------------------------------------
// 固定概率交换变异
// ---------------------------------------------------------------------------
void GeneticAlgorithm::mutate() {
    std::uniform_real_distribution<double> rate(0.0, 1.0);
    std::uniform_int_distribution<int> posDist(0, N - 1);

    for (auto& chrom : population_) {
        if (rate(rng_) < cfg_.mutRate) {
            int a = posDist(rng_), b = posDist(rng_);
            if (a != b) std::swap(chrom[a], chrom[b]);
        }
    }
}

// ---------------------------------------------------------------------------
// 自适应变异 (公式同自适应交叉, 作用于单个个体)
// ---------------------------------------------------------------------------
void GeneticAlgorithm::adaptiveMutate(int /*gen*/, double fmin, double favg, double /*denom*/) {
    std::uniform_real_distribution<double> rate(0.0, 1.0);
    std::uniform_int_distribution<int> posDist(0, N - 1);

    for (auto& chrom : population_) {
        int f = pathCost(chrom);
        double pm;
        if (f >= INF / 2 || f < favg) {
            pm = K_M_HIGH;
        } else {
            double ratio = (favg - f) / std::max(1.0, favg - fmin);
            pm = K_M_LOW + (K_M_HIGH - K_M_LOW) * ratio;
        }
        if (rate(rng_) < pm) {
            int a = posDist(rng_), b = posDist(rng_);
            if (a != b) std::swap(chrom[a], chrom[b]);
        }
    }
}

// ---------------------------------------------------------------------------
// 从最优染色体中取代价最小的 10 城路径
// ---------------------------------------------------------------------------
std::vector<int> GeneticAlgorithm::bestPath() const {
    int best = INF;
    int bestStart = 0;
    for (int start = 0; start <= 7; ++start) {
        int c = pathCostAt(best_, start);
        if (c < best) { best = c; bestStart = start; }
    }
    return std::vector<int>(best_.begin() + bestStart, best_.begin() + bestStart + 10);
}

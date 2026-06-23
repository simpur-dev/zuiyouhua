/**
 * 自适应蚁群算法求解旅行商问题 (TSP)
 *
 * 实验二：蚁群算法
 *
 * 算法概述：
 *   - 采用自适应信息素更新策略，根据迭代过程中的搜索状态动态调整挥发系数 rho
 *   - 每隔固定代数检测算法是否陷入停滞，若改善不足则增大 rho 以增强探索能力
 *   - 对全局最优路径实施精英增强，同时通过 tau_min / tau_max 限制信息素浓度
 *
 * 关键机制：
 *   1. 自适应挥发系数：停滞时 rho 增大以跳出局部最优，改善时 rho 减小以精细搜索
 *   2. 停滞检测与强化：连续代数无改善时，对最优路径信息素乘以 1.5 倍加速收敛
 *   3. 精英蚂蚁策略：每次迭代对全局最优路径额外沉积信息素
 *   4. 信息素边界约束：限制信息素在 [tau_min, tau_max] 范围内避免早熟或停滞
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <cfloat>

using namespace std;

#define MAXN 16       // 实际城市数量（跳过不存在的节点5后为16个）
#define M 20          // 蚂蚁种群规模
#define N 16          // 城市数量，与 MAXN 保持一致
#define MAX_GEN 300   // 最大迭代次数
#define INF_INT 10000 // 无边时的距离标记值

// ============================================================
// 实验数据
// 原始距离矩阵为 17×17（节点编号 0~16），其中节点 5 不存在。
// 映射规则：原始编号 → 内部连续编号（跳过 5）
//   0→0, 1→1, 2→2, 3→3, 4→4, 6→5,  7→6,  8→7,  9→8, 10→9,
//  11→10,12→11,13→12,14→13,15→14,16→15
// ============================================================
int dist_old[17][17] = {
    //0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15   16
    {INF_INT, INF_INT, INF_INT, 5, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, 3, 4},    // 0
    {INF_INT, INF_INT, 3, INF_INT, INF_INT, INF_INT, INF_INT, 7, INF_INT, 2, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 6, INF_INT},    // 1
    {INF_INT, 3, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 2, 6}, // 2
    {INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, 2, INF_INT, 2, INF_INT, 4, 5},          // 3
    {INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 3, 5, INF_INT, INF_INT, INF_INT, INF_INT},// 4
    {INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, 3, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4},// 5 (节点5不存在，跳过)
    {INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 3, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, INF_INT, 3},// 6
    {INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, 1, 2, INF_INT, INF_INT, INF_INT},     // 7
    {INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, 8, 2, INF_INT, 2, INF_INT, INF_INT, INF_INT, INF_INT},      // 8
    {INF_INT, 2, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 8, INF_INT, INF_INT, INF_INT, INF_INT, 5, 3, INF_INT, INF_INT},     // 9
    {INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 2, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, 3, INF_INT},// 10
    {4, INF_INT, INF_INT, 2, 3, INF_INT, 4, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 4, INF_INT, INF_INT, INF_INT, INF_INT},          // 11
    {INF_INT, INF_INT, INF_INT, INF_INT, 5, INF_INT, INF_INT, 1, 2, INF_INT, 4, 4, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT},           // 12
    {INF_INT, 7, INF_INT, 2, INF_INT, INF_INT, INF_INT, INF_INT, 2, 5, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT},    // 13
    {3, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, 3, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT},// 14
    {3, 6, 2, 4, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT},   // 15
    {4, INF_INT, 6, INF_INT, INF_INT, 4, 3, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT, INF_INT}     // 16
};

// 原始编号 → 内部连续编号（跳过不存在的节点5）
int oldToNew[17];
// 内部编号 → 原始编号（用于结果输出时还原真实节点编号）
int newToOld[16];

// ============================================================
// 全局数据结构
// ============================================================
int dist[MAXN][MAXN];           // 16×16 距离矩阵（无向），INF_INT 表示无边
double pheromone[MAXN][MAXN];    // 信息素浓度矩阵

// ============================================================
// 算法参数
// ============================================================
// alpha：信息素重要程度因子，控制蚂蚁沿信息素浓度选择路径的倾向
// beta：启发式因子重要程度，控制基于距离的贪婪选择倾向
// rho：信息素挥发系数，值越大信息素挥发越快，有利于探索但不利于利用
// Q：信息素增强系数，每只蚂蚁在其走过的路径上沉积的信息素总量
double alpha = 1.0;
double beta = 5.0;
double rho = 0.5;
double Q = 100.0;

// 自适应参数
double tau0;                   // 初始信息素浓度（基于平均边权重计算）
double tau_max;                // 信息素上限，防止某些路径信息素过度积累导致早熟
double tau_min;                // 信息素下限，防止某些路径信息素完全蒸发导致无法被选择
double rho_max = 0.9;          // 挥发系数上限
double rho_min = 0.1;          // 挥发系数下限
double avg_dist = 0;           // 边的平均权重，用于参数初始化和自适应调整
double adapt_threshold = 0.05; // 自适应阈值：改善率低于此值时认为陷入停滞

// ============================================================
// 蚂蚁结构
// ============================================================
struct Ant {
    int path[N];    // 访问路径（内部编号）
    int visited[N]; // 城市访问标记，visited[i]=1 表示已访问
    double length; // 路径总长度
};

struct Ant bestAnt; // 记录全局最优蚂蚁

// ========================================================================
// 辅助函数
// ========================================================================

/**
 * 构建原始编号与内部连续编号之间的双向映射。
 * 由于原始编号中存在节点5（不存在），需要将其跳过，使得内部编号连续。
 */
void initMapping() {
    int cnt = 0;
    for (int i = 0; i < 17; i++) {
        if (i == 5) {
            oldToNew[i] = -1; // 标记为不存在
        } else {
            oldToNew[i] = cnt;
            newToOld[cnt] = i;
            cnt++;
        }
    }
}

/**
 * 将 17×17 原始距离矩阵压缩为 16×16 的内部矩阵。
 * TSP 为无向图，对角线路段取两个方向中的较小值以消除原始数据的不一致。
 */
void initDist() {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            dist[i][j] = INF_INT;

    for (int i = 0; i < 17; i++) {
        for (int j = 0; j < 17; j++) {
            // 只处理两端都存在且有边的项
            if (oldToNew[i] >= 0 && oldToNew[j] >= 0 && dist_old[i][j] != INF_INT) {
                int ni = oldToNew[i];
                int nj = oldToNew[j];
                // 无向图取最小值，保证对称性
                if (dist[ni][nj] == INF_INT || dist_old[i][j] < dist[ni][nj]) {
                    dist[ni][nj] = dist_old[i][j];
                    dist[nj][ni] = dist_old[i][j];
                }
            }
        }
    }
}

/**
 * 计算所有有效边的平均距离，用于初始化信息素参数。
 */
double avgEdgeWeight() {
    double sum = 0;
    int cnt = 0;
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            if (dist[i][j] < INF_INT) {
                sum += dist[i][j];
                cnt++;
            }
        }
    }
    return (cnt > 0) ? sum / cnt : 1.0;
}

/**
 * 初始化信息素矩阵，所有边初始浓度相同（tau0）。
 * tau0 设为 1/(平均边权 × 城市数)，使算法在初始阶段具有合理的搜索范围。
 */
void initPheromone() {
    avg_dist = avgEdgeWeight();
    tau0 = 1.0 / (avg_dist * N);
    tau_max = 1.0 / (avg_dist * N) * (1.0 - rho_min) * (N - 1);
    tau_min = tau_max / (2.0 * N);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            pheromone[i][j] = (i == j) ? 0 : tau0;
        }
    }
}

/**
 * 启发式函数：返回边 (i,j) 的能见度，即距离的倒数。
 * 无边的两节点返回 0，使得它们在轮盘赌选择中永远不会被选中。
 */
double heuristic(int i, int j) {
    return (dist[i][j] == INF_INT) ? 0.0 : (1.0 / dist[i][j]);
}

// ========================================================================
// 蚂蚁行为
// ========================================================================

/**
 * 初始化一只蚂蚁，从指定城市 start 出发。
 */
void initAnt(Ant& ant, int start) {
    fill(ant.visited, ant.visited + N, 0);
    ant.path[0] = start;
    ant.visited[start] = 1;
    ant.length = 0;
}

/**
 * 基于加权概率选择下一个访问城市（轮盘赌机制）。
 * 选择概率 P(i,j) = pheromone[i][j]^alpha * heuristic(i,j)^beta / sum(...)
 */
int selectNext(Ant& ant, int cur) {
    vector<int> candidates;
    vector<double> probs;
    double sum = 0;

    for (int j = 0; j < N; j++) {
        if (!ant.visited[j] && dist[cur][j] < INF_INT) {
            double val = pow(pheromone[cur][j], alpha) * pow(heuristic(cur, j), beta);
            candidates.push_back(j);
            probs.push_back(val);
            sum += val;
        }
    }

    if (candidates.empty()) return -1; // 无可选邻居，搜索失败

    // 轮盘赌：生成 [0, sum) 随机数，累计相减确定落点
    double r = (sum > 0) ? (rand() / (double)RAND_MAX) * sum : 0;
    double cumsum = 0;
    for (size_t k = 0; k < candidates.size(); k++) {
        cumsum += probs[k];
        if (cumsum >= r) return candidates[k];
    }
    return candidates.back();
}

/**
 * 蚂蚁根据状态转移规则构建完整路径（访问所有城市后返回起点）。
 * 若无法返回起点，则该解无效（路径长度设为一个很大的数）。
 */
void constructSolution(Ant& ant) {
    int cur = ant.path[0];
    for (int k = 1; k < N; k++) {
        int nxt = selectNext(ant, cur);
        if (nxt == -1) {
            ant.length = 1e9; // 无法继续，解无效
            return;
        }
        ant.path[k] = nxt;
        ant.visited[nxt] = 1;
        ant.length += dist[cur][nxt];
        cur = nxt;
    }
    // 最后返回起点
    if (dist[cur][ant.path[0]] < INF_INT) {
        ant.length += dist[cur][ant.path[0]];
    } else {
        ant.length = 1e9; // 无法返回起点，解无效
    }
}

// ========================================================================
// 信息素更新（核心自适应机制）
// ========================================================================

/**
 * 自适应信息素更新：挥发 → 沉积 → 强化 → 限幅。
 *
 * 自适应策略：
 *   - 每 10 代检测一次改善率。若改善率 < adapt_threshold（算法趋于停滞），
 *     则增大 rho（最高至 rho_max）以增强探索；若改善充分，则减小 rho
 *     （最低至 rho_min）以精细利用当前最优解。
 *   - 若本代最优路径长度较上一代无改善，则对该路径信息素额外乘以 1.5，
 *     进一步引导搜索方向。
 *   - 所有信息素始终限制在 [tau_min, tau_max] 范围内，防止早熟或停滞。
 */
void updatePheromone(Ant ants[], int gen) {
    double current_rho;

    // --- 自适应挥发系数调整（每 10 代检测一次） ---
    if (gen > 0 && gen % 10 == 0) {
        double improvement = (bestAnt.length > 0) ?
            (avg_dist - bestAnt.length) / avg_dist : 0;
        if (improvement < adapt_threshold) {
            current_rho = min(rho + 0.1, rho_max); // 停滞：增大挥发
        } else {
            current_rho = max(rho - 0.05, rho_min); // 改善：减小挥发
        }
    } else {
        current_rho = rho;
    }

    // --- 步骤1：信息素挥发（所有边按比例衰减） ---
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i != j) {
                pheromone[i][j] *= (1.0 - current_rho);
                if (pheromone[i][j] < tau_min) pheromone[i][j] = tau_min;
            }
        }
    }

    // --- 步骤2：精英增强（仅对全局最优路径沉积信息素） ---
    for (int k = 0; k < N - 1; k++) {
        int i = bestAnt.path[k];
        int j = bestAnt.path[k + 1];
        pheromone[i][j] += Q / bestAnt.length;
        pheromone[j][i] += Q / bestAnt.length;
    }
    int last = bestAnt.path[N - 1];
    int first = bestAnt.path[0];
    pheromone[last][first] += Q / bestAnt.length;
    pheromone[first][last] += Q / bestAnt.length;

    // --- 步骤3：停滞检测与额外强化 ---
    static Ant prevBest = bestAnt;
    if (gen > 0 && bestAnt.length >= prevBest.length - 1e-6) {
        // 无改善：将最优路径信息素乘以 1.5，加速引导
        for (int k = 0; k < N - 1; k++) {
            int i = bestAnt.path[k];
            int j = bestAnt.path[k + 1];
            pheromone[i][j] *= 1.5;
            pheromone[j][i] *= 1.5;
        }
        int l = bestAnt.path[N - 1];
        int f = bestAnt.path[0];
        pheromone[l][f] *= 1.5;
        pheromone[f][l] *= 1.5;
    }
    prevBest = bestAnt;

    // --- 步骤4：信息素上限约束（防止早熟） ---
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (pheromone[i][j] > tau_max) pheromone[i][j] = tau_max;
        }
    }
}

// ========================================================================
// 主算法流程
// ========================================================================

void runACO() {
    Ant ants[M];

    initPheromone();
    bestAnt.length = 1e9;

    for (int gen = 0; gen < MAX_GEN; gen++) {
        // 所有蚂蚁并行构建解（每只蚂蚁从不同城市出发，保证初始多样性）
        for (int k = 0; k < M; k++) {
            initAnt(ants[k], k % N);
            constructSolution(ants[k]);
        }

        // 更新全局最优解
        for (int k = 0; k < M; k++) {
            if (ants[k].length < bestAnt.length) {
                bestAnt = ants[k];
            }
        }

        // 自适应信息素更新
        updatePheromone(ants, gen);

        // 每 30 代输出一次搜索进度
        if (gen % 30 == 0 || gen == MAX_GEN - 1) {
            cout << "Generation " << setw(3) << gen
                 << " | Best Length: " << fixed << setprecision(2) << bestAnt.length
                 << " | Avg: " << fixed << setprecision(2) << avg_dist << endl;
        }

        // 自适应阈值随迭代衰减（初期宽松判断停滞，后期严格）
        if (gen > 0 && gen % 50 == 0) {
            adapt_threshold *= 0.95;
        }
    }
}

// ========================================================================
// 结果输出
// ========================================================================

void printResult() {
    cout << "\n========== 实验结果 ==========" << endl;
    cout << "节点数: " << N << " (原始编号5不存在)" << endl;
    cout << "最优路径长度: " << fixed << setprecision(2) << bestAnt.length << endl;
    cout << "最优路径 (内部编号 -> 原始编号):" << endl;
    cout << "  ";
    for (int k = 0; k < N; k++) {
        cout << bestAnt.path[k] << "(" << newToOld[bestAnt.path[k]] << ")";
        if (k < N - 1) cout << " -> ";
    }
    cout << " -> " << bestAnt.path[0] << "(" << newToOld[bestAnt.path[0]] << ") [返回起点]" << endl;

    cout << "\n各段距离明细:" << endl;
    double total = 0;
    for (int k = 0; k < N - 1; k++) {
        int a = bestAnt.path[k], b = bestAnt.path[k + 1];
        cout << "  " << a << "(" << newToOld[a] << ") -> " << b << "(" << newToOld[b]
             << "): " << dist[a][b] << endl;
        total += dist[a][b];
    }
    int last = bestAnt.path[N - 1], first = bestAnt.path[0];
    cout << "  " << last << "(" << newToOld[last] << ") -> " << first << "(" << newToOld[first]
         << "): " << dist[last][first] << endl;
    total += dist[last][first];
    cout << "  合计: " << total << endl;

    cout << "\n算法参数配置:" << endl;
    cout << "  蚂蚁数 M = " << M << ", 最大迭代 MAX_GEN = " << MAX_GEN << endl;
    cout << "  alpha = " << alpha << " (信息素重要程度)" << endl;
    cout << "  beta = " << beta << " (启发式重要程度)" << endl;
    cout << "  挥发系数 rho = " << rho << ", 自适应范围 [" << rho_min << ", " << rho_max << "]" << endl;
    cout << "  信息素增强系数 Q = " << Q << endl;
    cout << "  信息素边界: tau0 = " << tau0 << ", [tau_min, tau_max] = [" << tau_min << ", " << tau_max << "]" << endl;
}

void printDistMatrix() {
    cout << "\n距离矩阵 (16x16, 行列均为内部编号，括号内为原始编号):" << endl;
    cout << setw(3) << " ";
    for (int j = 0; j < N; j++) cout << setw(4) << j;
    cout << " (orig)" << endl;
    for (int i = 0; i < N; i++) {
        cout << setw(3) << i << "(" << setw(2) << newToOld[i] << ")";
        for (int j = 0; j < N; j++) {
            if (dist[i][j] >= INF_INT)
                cout << setw(4) << "INF";
            else
                cout << setw(4) << dist[i][j];
        }
        cout << endl;
    }
}

int main() {
    cout << "========================================" << endl;
    cout << "  自适应蚁群算法求解旅行商问题 (TSP)" << endl;
    cout << "  实验二" << endl;
    cout << "========================================" << endl;

    srand((unsigned)time(nullptr));

    initMapping();
    initDist();
    printDistMatrix();

    cout << "\n开始运行自适应蚁群算法..." << endl;
    runACO();
    printResult();

    return 0;
}

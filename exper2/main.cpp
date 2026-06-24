/**
 * 自适应蚁群算法求 TSP（实验二）
 *
 * 思路简述：
 *   - 每只蚂蚁按信息素 + 距离倒数的加权概率选下一站，跑完一圈就是一条解
 *   - 跑完全部蚂蚁后，给走过的好路径（尤其全局最优）加信息素
 *   - 挥发系数 rho 不是固定的：算法停滞时调大 rho 让次优路径更快消散、
 *     帮助跳出；正常推进时调小 rho 保留信息素、让搜索更精细
 *   - 信息素浓度始终夹在 [tau_min, tau_max] 之间，防止某条边被无限放大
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

#define MAXN 17       // 实际城市数量（图中共17个节点：1~18 跳过5）
#define M 20          // 蚂蚁种群规模
#define N 17          // 城市数量，与 MAXN 保持一致
#define MAX_GEN 300   // 最大迭代次数
#define INF_INT 10000 // 无边时的距离标记值
#define OLD_SIZE 19   // 原始编号范围 1~18（含不存在的5）

// ============================================================
// 数据
// 图中节点编号 1~18，但 5 不存在，剩下 17 个。算法内部用 0~16
// 的连续编号跑，节点 5 在映射时被跳过。
// 边权按图手抄成一张边表（u v w），比写矩阵不容易出错。
// ============================================================
int dist_old[OLD_SIZE][OLD_SIZE]; // 原始编号下的距离矩阵，1~18

// 旧编号 ↔ 新编号（连续化）的双向映射
int oldToNew[OLD_SIZE];
int newToOld[N];

// 用边表把 dist_old 填上。每条无向边都写两次
void initDistOld() {
    for (int i = 0; i < OLD_SIZE; i++)
        for (int j = 0; j < OLD_SIZE; j++)
            dist_old[i][j] = INF_INT;

    struct Edge { int u, v, w; };
    const Edge edges[] = {
        {1, 2, 2}, {2, 11, 2},
        {2, 3, 3},
        {1, 4, 5}, {1, 13, 5}, {1, 17, 4}, {1, 18, 4},
        {3, 17, 2}, {3, 18, 6},
        {4, 13, 2}, {4, 15, 2}, {4, 17, 4},
        {6, 7, 3}, {6, 13, 3}, {6, 14, 5}, {6, 18, 4},
        {7, 8, 3}, {7, 18, 4},
        {8, 13, 2}, {8, 18, 4},
        {9, 10, 4}, {9, 12, 2}, {9, 13, 4}, {9, 15, 2},
        {10, 11, 8}, {10, 14, 1},
        {11, 12, 7}, {11, 15, 5}, {11, 16, 3},
        {12, 14, 4}, {12, 16, 3},
        {13, 14, 4}
    };
    const int E = sizeof(edges) / sizeof(edges[0]);
    for (int k = 0; k < E; k++) {
        dist_old[edges[k].u][edges[k].v] = edges[k].w;
        dist_old[edges[k].v][edges[k].u] = edges[k].w;
    }
}

// ============================================================
// 数据结构与参数
// ============================================================
int dist[MAXN][MAXN];           // 内部编号下的距离矩阵，INF_INT 表示不通
double pheromone[MAXN][MAXN];   // 信息素浓度

// 基本参数
double alpha = 1.0;             // 信息素权重：越大越倾向走老路
double beta  = 5.0;             // 距离权重：越大越贪心（爱挑近的）
double rho   = 0.5;             // 信息素挥发系数（每轮乘 (1-rho)）
double Q     = 100.0;           // 一只蚂蚁走过一条边会留下多少信息素（≈ Q/路径长）

// 自适应相关
double tau0;                    // 信息素初值
double tau_max;                 // 信息素上限，防止某条边独大
double tau_min;                 // 信息素下限，防止某条边彻底被忘掉
double rho_max  = 0.9;          // 挥发系数最大
double rho_min  = 0.1;          // 挥发系数最小
double avg_dist = 0;            // 当前图所有有效边的平均长度
double adapt_threshold = 0.05;  // 改善率低于此值判定为停滞

// ============================================================
// 蚂蚁
// ============================================================
struct Ant {
    int path[N];     // 走过的城市顺序
    int visited[N];  // 是否已访问
    double length;   // 总路径长
};

struct Ant bestAnt;  // 当前找到的全局最优

// ========================================================================
// 辅助函数
// ========================================================================

// 把编号映射建好：旧编号 1~18（跳过 5）→ 内部 0~16
void initMapping() {
    int cnt = 0;
    for (int i = 1; i < OLD_SIZE; i++) {     // 1~18
        if (i == 5) {
            oldToNew[i] = -1;                // 5 不存在
        } else {
            oldToNew[i] = cnt;
            newToOld[cnt] = i;
            cnt++;
        }
    }
}

// 把旧距离矩阵压缩成内部的 17×17。两端有一个是 5 就跳过
void initDist() {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            dist[i][j] = INF_INT;

    for (int i = 1; i < OLD_SIZE; i++) {
        if (oldToNew[i] < 0) continue;
        for (int j = 1; j < OLD_SIZE; j++) {
            if (oldToNew[j] < 0) continue;
            if (dist_old[i][j] != INF_INT) {
                int ni = oldToNew[i];
                int nj = oldToNew[j];
                dist[ni][nj] = dist_old[i][j];
                dist[nj][ni] = dist_old[i][j];
            }
        }
    }
}

// 算所有有效边的平均长度，用来定信息素的初值和上下限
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

// 信息素全部初始化成 tau0，对角线置 0
void initPheromone() {
    avg_dist = avgEdgeWeight();
    tau0     = 1.0 / (avg_dist * N);
    tau_max  = tau0 * (1.0 - rho_min) * (N - 1);
    tau_min  = tau_max / (2.0 * N);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            pheromone[i][j] = (i == j) ? 0 : tau0;
}

// 1/dij 形式的启发式信息，不通就返回 0
double heuristic(int i, int j) {
    return (dist[i][j] == INF_INT) ? 0.0 : (1.0 / dist[i][j]);
}

// ========================================================================
// 蚂蚁行为
// ========================================================================

// 把一只蚂蚁清空，并让它从 start 出发
void initAnt(Ant& ant, int start) {
    fill(ant.visited, ant.visited + N, 0);
    ant.path[0]    = start;
    ant.visited[start] = 1;
    ant.length     = 0;
}

// 轮盘赌选下一站。P(i,j) = tau^alpha * (1/d)^beta，
// 累加概率后用一个 [0,sum) 的随机数决定落到谁头上
int selectNext(Ant& ant, int cur) {
    vector<int>    candidates;
    vector<double> probs;
    double sum = 0;

    for (int j = 0; j < N; j++) {
        if (ant.visited[j]) continue;
        if (dist[cur][j] >= INF_INT) continue;
        double val = pow(pheromone[cur][j], alpha)
                   * pow(heuristic(cur, j), beta);
        candidates.push_back(j);
        probs.push_back(val);
        sum += val;
    }
    if (candidates.empty()) return -1;   // 死胡同，放弃

    double r       = (sum > 0) ? (rand() / (double)RAND_MAX) * sum : 0;
    double cumsum  = 0;
    for (size_t k = 0; k < candidates.size(); k++) {
        cumsum += probs[k];
        if (cumsum >= r) return candidates[k];
    }
    return candidates.back();
}

// 一只蚂蚁走完所有城市再回到起点
void constructSolution(Ant& ant) {
    int cur = ant.path[0];
    for (int k = 1; k < N; k++) {
        int nxt = selectNext(ant, cur);
        if (nxt == -1) {            // 中途卡住
            ant.length = 1e9;
            return;
        }
        ant.path[k]      = nxt;
        ant.visited[nxt] = 1;
        ant.length      += dist[cur][nxt];
        cur = nxt;
    }
    // 回到起点
    if (dist[cur][ant.path[0]] < INF_INT) {
        ant.length += dist[cur][ant.path[0]];
    } else {
        ant.length = 1e9;            // 回不去，整条路作废
    }
}

// ============================================================
// 信息素更新
// 每代做四件事：先调 rho、再挥发、再加信息素、最后夹在上下限里
// ============================================================

// 给最优路径的每条边加一份信息素（无向图要加两次）
static void depositOnBest() {
    for (int k = 0; k < N - 1; k++) {
        int i = bestAnt.path[k];
        int j = bestAnt.path[k + 1];
        double d = Q / bestAnt.length;
        pheromone[i][j] += d;
        pheromone[j][i] += d;
    }
    int last  = bestAnt.path[N - 1];
    int first = bestAnt.path[0];
    double d  = Q / bestAnt.length;
    pheromone[last][first]  += d;
    pheromone[first][last]  += d;
}

// 把最优路径信息素再额外乘 1.5（停滞时的强化）
static void boostBest() {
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

// 信息素上下限裁剪
static void clampPheromone() {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            if (pheromone[i][j] > tau_max) pheromone[i][j] = tau_max;
            if (pheromone[i][j] < tau_min) pheromone[i][j] = tau_min;
        }
}

void updatePheromone(int gen) {
    // 1) 自适应 rho：每 10 代看一次
    //    停滞（最优解改善太少）→ 加大 rho 让次优信息素快散；
    //    有改善 → 减小 rho 把当前信息素留住，做精细搜索
    static double current_rho = rho;
    if (gen > 0 && gen % 10 == 0) {
        double improvement = (bestAnt.length > 0)
            ? (avg_dist - bestAnt.length) / avg_dist : 0;
        if (improvement < adapt_threshold)
            current_rho = min(current_rho + 0.1, rho_max);
        else
            current_rho = max(current_rho - 0.05, rho_min);
    }

    // 2) 挥发：对角线不动
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if (i != j)
                pheromone[i][j] *= (1.0 - current_rho);

    // 3) 精英蚂蚁在最优路上加信息素
    depositOnBest();

    // 4) 本代没出新解，就把最优路信息素再叠 1.5 倍
    static Ant prevBest;
    static bool prevBestSet = false;
    if (prevBestSet && gen > 0 && bestAnt.length >= prevBest.length - 1e-6) {
        boostBest();
    }
    prevBest    = bestAnt;
    prevBestSet = true;

    // 5) 限幅
    clampPheromone();
}

// ============================================================
// 主流程
// ============================================================
void runACO() {
    Ant ants[M];
    initPheromone();
    bestAnt.length = 1e9;

    for (int gen = 0; gen < MAX_GEN; gen++) {
        // 每只蚂蚁从不同城市出发，凑出 M 条解
        for (int k = 0; k < M; k++) {
            initAnt(ants[k], k % N);
            constructSolution(ants[k]);
        }

        // 取全局最优
        for (int k = 0; k < M; k++)
            if (ants[k].length < bestAnt.length)
                bestAnt = ants[k];

        updatePheromone(gen);

        // 每 30 代打一次进度
        if (gen % 30 == 0 || gen == MAX_GEN - 1) {
            cout << "Generation " << setw(3) << gen
                 << " | Best Length: " << fixed << setprecision(2) << bestAnt.length
                 << " | Avg: "           << fixed << setprecision(2) << avg_dist
                 << endl;
        }

        // 后期判断停滞的标准变严
        if (gen > 0 && gen % 50 == 0)
            adapt_threshold *= 0.95;
    }
}

// ============================================================
// 输出
// ============================================================
void printResult() {
    cout << "\n========== 实验结果 ==========" << endl;
    cout << "节点数: " << N << " (原始编号 5 不存在)" << endl;
    cout << "最优路径长度: " << fixed << setprecision(2) << bestAnt.length << endl;

    cout << "\n最优路径 (内部编号 -> 原始编号):" << endl;
    cout << "  ";
    for (int k = 0; k < N; k++) {
        cout << bestAnt.path[k] << "(" << newToOld[bestAnt.path[k]] << ")";
        if (k < N - 1) cout << " -> ";
    }
    cout << " -> " << bestAnt.path[0] << "(" << newToOld[bestAnt.path[0]] << ") [回到起点]"
         << endl;

    cout << "\n各段距离:" << endl;
    double total = 0;
    for (int k = 0; k < N - 1; k++) {
        int a = bestAnt.path[k], b = bestAnt.path[k + 1];
        cout << "  " << a << "(" << newToOld[a] << ") -> "
             << b << "(" << newToOld[b] << "): " << dist[a][b] << endl;
        total += dist[a][b];
    }
    int last  = bestAnt.path[N - 1];
    int first = bestAnt.path[0];
    cout << "  " << last << "(" << newToOld[last] << ") -> "
         << first << "(" << newToOld[first] << "): " << dist[last][first] << endl;
    total += dist[last][first];
    cout << "  合计: " << total << endl;

    cout << "\n参数配置:" << endl;
    cout << "  蚂蚁数 M = " << M << ", 迭代数 MAX_GEN = " << MAX_GEN << endl;
    cout << "  alpha = " << alpha << " (信息素权重)" << endl;
    cout << "  beta  = " << beta  << " (距离权重)"   << endl;
    cout << "  rho   = " << rho   << ", 自适应范围 [" << rho_min << ", " << rho_max << "]" << endl;
    cout << "  Q     = " << Q     << endl;
    cout << "  tau0  = " << tau0
         << ", [tau_min, tau_max] = [" << tau_min << ", " << tau_max << "]" << endl;
}

void printDistMatrix() {
    cout << "\n距离矩阵 (" << N << "x" << N
         << ", 行 = 内部编号 / 原始编号):" << endl;
    cout << setw(3) << " ";
    for (int j = 0; j < N; j++) cout << setw(4) << j;
    cout << endl;
    for (int i = 0; i < N; i++) {
        cout << setw(3) << i << "(" << setw(2) << newToOld[i] << ")";
        for (int j = 0; j < N; j++)
            cout << setw(4) << (dist[i][j] >= INF_INT ? "INF" : to_string(dist[i][j]));
        cout << endl;
    }
}

int main() {
    cout << "========================================" << endl;
    cout << "  自适应蚁群算法求 TSP" << endl;
    cout << "  实验二" << endl;
    cout << "========================================" << endl;

    srand((unsigned)time(nullptr));

    initMapping();
    initDistOld();
    initDist();
    printDistMatrix();

    cout << "\n开始运行..." << endl;
    runACO();
    printResult();
    return 0;
}

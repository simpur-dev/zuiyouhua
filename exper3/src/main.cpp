#include "ga.h"
#include <iostream>
#include <iomanip>

// 用法: ./ga [popSize] [crossRate] [mutRate] [maxGen] [seed]
int main(int argc, char* argv[]) {
    GAConfig cfg(200, 0.85, 0.10, 3000, 2);

    if (argc >= 2) cfg.popSize    = std::atoi(argv[1]);
    if (argc >= 3) cfg.crossRate = std::atof(argv[2]);
    if (argc >= 4) cfg.mutRate   = std::atof(argv[3]);
    if (argc >= 5) cfg.maxGen    = std::atoi(argv[4]);
    if (argc >= 6) cfg.seed       = std::atoi(argv[5]);

    std::cout << "========================================\n"
              << "  GA: 10-City Shortest Path (17 nodes)\n"
              << "========================================\n"
              << "popSize   = " << cfg.popSize   << "\n"
              << "crossRate = " << cfg.crossRate << "\n"
              << "mutRate   = " << cfg.mutRate   << "\n"
              << "maxGen    = " << cfg.maxGen    << "\n"
              << "seed      = " << cfg.seed      << "\n"
              << "----------------------------------------\n";

    GeneticAlgorithm ga(cfg);
    ga.run();

    auto path = ga.bestPath();
    std::cout << "\n最优路径（共 10 城）:\n  ";
    for (int i = 0; i < (int)path.size(); ++i) {
        std::cout << path[i] << (i + 1 < (int)path.size() ? " -> " : "\n");
    }
    std::cout << "\n最短距离: " << ga.bestFitness() << "\n";

    // 收敛过程
    const auto& hist = ga.progress();
    std::cout << "\n收敛过程（前 20 代）:\n";
    int show = std::min(20, (int)hist.size());
    for (int i = 0; i < show; ++i) {
        std::cout << "  Gen " << std::setw(4) << i
                  << " | Best cost = " << hist[i] << "\n";
    }
    if ((int)hist.size() > show) {
        std::cout << "  ...\n"
                  << "  Gen " << std::setw(4) << hist.size() - 1
                  << " | Best cost = " << hist.back() << "\n";
    }
    return 0;
}

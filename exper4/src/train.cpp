// train.cpp - 在 MNIST 数据集上训练和评估 3 层 BP 神经网络
//
// 用法:
//   ./bp_mnist train [epochs] [batch_size] [lr] [train_subset] [hidden] [optimizer]
//   ./bp_mnist test  <model.bin> [hidden]
//
// 参数说明:
//   epochs: 训练轮数 (default: 10)
//   batch_size: 批大小 (default: 64)
//   lr: 学习率 (default: 0.001)
//   train_subset: 训练样本上限，-1 表示使用全部 (default: -1)
//   hidden: 隐藏层神经元数量 (default: 256)
//   optimizer: 优化器类型，sgd | adam (default: adam)
//
// 数据目录可通过环境变量 MNIST_DIR 指定 (default: "data")

#include "tensor.h"
#include "mnist_loader.h"
#include "bpnn.h"

#include <iostream>
#include <vector>
#include <string>
#include <memory>
#include <random>
#include <chrono>
#include <algorithm>
#include <cstdlib>

using namespace bp;

// ---------------------------------------------------------------------------
// 评估函数
//   在给定数据集上计算模型的分类准确率
//   max_n: 最多评估多少个样本，-1 表示全部
//   返回值: 准确率 (%)
// ---------------------------------------------------------------------------
static float evaluate(BPNet& net, const MnistData& data, int max_n = -1) {
    const int n = (max_n > 0 && max_n < (int)data.images.size())
                  ? max_n : (int)data.images.size();
    int correct = 0;
    for (int i = 0; i < n; ++i) {
        if (net.predict(data.images[i]) == data.labels[i]) ++correct;
    }
    float acc = 100.0f * correct / n;
    std::cout << "  eval: " << correct << "/" << n << "  acc=" << acc << "%\n";
    return acc;
}

// ---------------------------------------------------------------------------
// 训练命令
// ---------------------------------------------------------------------------
static int cmd_train(int argc, char** argv) {
    // 解析命令行参数
    const int    epochs  = argc > 2 ? std::atoi(argv[2]) : 10;
    const int    batch   = argc > 3 ? std::atoi(argv[3]) : 64;
    const float  lr      = argc > 4 ? std::atof(argv[4]) : 0.001f;
    const int    subset  = argc > 5 ? std::atoi(argv[5]) : -1;
    const int    hidden  = argc > 6 ? std::atoi(argv[6]) : 256;
    const std::string opt_name = (argc > 7) ? argv[7] : "adam";

    // 数据目录（支持环境变量覆盖）
    const char* data_env = std::getenv("MNIST_DIR");
    const std::string data_dir = data_env ? data_env : "data";

    std::cout << "[config] epochs=" << epochs
              << " batch=" << batch
              << " lr=" << lr
              << " hidden=" << hidden
              << " optimizer=" << opt_name
              << " train_subset=" << subset
              << " data_dir=" << data_dir << "\n";

    // 加载训练集
    MnistData train_data;
    if (!load_idx_images(data_dir + "/train-images-idx3-ubyte.ubyte", train_data, subset)) return 1;
    if (!load_idx_labels(data_dir + "/train-labels-idx1-ubyte.ubyte", train_data, subset)) return 1;
    std::cout << "loaded " << train_data.images.size() << " training samples\n";

    // 加载测试集（用于训练过程中评估）
    MnistData test_subset;
    if (!load_idx_images(data_dir + "/t10k-images-idx3-ubyte.ubyte", test_subset, 2000)) return 1;
    if (!load_idx_labels(data_dir + "/t10k-labels-idx1-ubyte.ubyte", test_subset, 2000)) return 1;
    std::cout << "loaded " << test_subset.images.size() << " test samples (eval subset)\n";

    // 初始化网络和优化器
    std::mt19937 rng(42);
    BPNet net(hidden, rng);

    std::unique_ptr<Optimizer> opt;
    if (opt_name == "sgd") {
        opt = std::unique_ptr<Optimizer>(new SGD(lr, 0.9f));
    } else {
        opt = std::unique_ptr<Optimizer>(new Adam(lr));
    }
    opt->first_step(net);  // 初始化优化器状态（如 Adam 的动量向量）
    std::cout << "optimizer: " << opt->name() << "\n";

    // 样本索引数组（用于打乱顺序）
    const int N = (int)train_data.images.size();
    std::vector<int> idx(N);
    for (int i = 0; i < N; ++i) idx[i] = i;

    const auto t_start = std::chrono::steady_clock::now();

    // 外层循环: 遍历所有 epoch
    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(idx.begin(), idx.end(), rng);  // 打乱训练顺序
        double ep_loss = 0.0;
        int    ep_correct = 0;
        const auto t0 = std::chrono::steady_clock::now();

        // 内层循环: mini-batch SGD
        for (int b0 = 0; b0 < N; b0 += batch) {
            const int b1 = std::min(N, b0 + batch);  // 当前 batch 的结束索引
            net.zero_grad();  // 清零梯度（因为梯度是累积的）

            double bl_loss = 0.0;
            // 遍历当前 batch 中的每个样本
            for (int bi = b0; bi < b1; ++bi) {
                const int i = idx[bi];
                // 前向传播 + 反向传播（梯度累积到 gW/gb 中）
                bl_loss += net.forward(train_data.images[i], train_data.labels[i]);
                net.backward();

                // 统计当前 batch 的正确预测数
                int pred = 0;
                float best = net.probs[0];
                for (int k = 1; k < 10; ++k) {
                    if (net.probs[k] > best) { best = net.probs[k]; pred = k; }
                }
                if (pred == train_data.labels[i]) ++ep_correct;
            }

            // 一次参数更新（所有样本的梯度取平均隐含在累积更新中）
            opt->step(net);
            ep_loss += bl_loss;

            // 每 50 个 batch 输出一次进度
            if (((b1 / batch) % 50) == 0) {
                std::cout << "  ep " << (ep + 1) << "  batch " << (b1 / batch)
                          << "/" << ((N + batch - 1) / batch)
                          << "  avg_loss=" << (bl_loss / (b1 - b0)) << "\r" << std::flush;
            }
        }

        // 本 epoch 结束，计算并打印统计信息
        const double sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0).count();
        std::cout << "\n[epoch " << (ep + 1) << "/" << epochs
                  << "] loss=" << (ep_loss / N)
                  << " train_acc=" << (100.0 * ep_correct / N) << "%"
                  << "  (" << sec << " s)\n";
        std::cout << "[eval on test subset]\n";
        evaluate(net, test_subset);
    }

    const double total_sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start).count();
    std::cout << "[total] " << total_sec << " s\n";

    // 训练完成，保存模型
    save_model(net, "model.bin");

    // 最终评估: 在完整测试集上评估
    std::cout << "\n[final] full test set evaluation\n";
    MnistData test_full;
    if (!load_idx_images(data_dir + "/t10k-images-idx3-ubyte.ubyte", test_full, -1)) return 1;
    if (!load_idx_labels(data_dir + "/t10k-labels-idx1-ubyte.ubyte", test_full, -1)) return 1;
    evaluate(net, test_full);
    return 0;
}

// ---------------------------------------------------------------------------
// 测试命令: 加载模型文件，在完整测试集上评估
// ---------------------------------------------------------------------------
static int cmd_test(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " test <model.bin> [hidden]\n";
        return 1;
    }
    const char* data_env = std::getenv("MNIST_DIR");
    const std::string data_dir = data_env ? data_env : "data";
    const int hidden = (argc > 3) ? std::atoi(argv[3]) : 256;

    std::mt19937 rng(0);
    BPNet net(hidden, rng);
    load_model(net, rng, argv[2]);

    MnistData test_data;
    if (!load_idx_images(data_dir + "/t10k-images-idx3-ubyte.ubyte", test_data, -1)) return 1;
    if (!load_idx_labels(data_dir + "/t10k-labels-idx1-ubyte.ubyte", test_data, -1)) return 1;
    std::cout << "test set: " << test_data.images.size() << " images\n";
    evaluate(net, test_data);
    return 0;
}

// ---------------------------------------------------------------------------
// 程序入口
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "train";
    if (cmd == "test") return cmd_test(argc, argv);
    if (cmd == "train") return cmd_train(argc, argv);
    std::cerr << "usage: " << argv[0] << " [train|test] ...\n";
    return 1;
}

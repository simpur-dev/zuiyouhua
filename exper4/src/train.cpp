///全量测试命令：./build/bp_mnist train 20 64 0.001 -1 256 adam
// train.cpp — 在 MNIST 上训练和评估 3 层 BP 神经网络。
//
// 用法：
//   ./bp_mnist train [epochs] [batch_size] [lr] [train_subset] [hidden] [optimizer]
//   ./bp_mnist test  <model.bin> [hidden]
//
// 参数（省略时取默认值）：
//   epochs       训练轮数             （默认 10）
//   batch_size   mini-batch 大小       （默认 64）
//   lr           学习率                （默认 0.001）
//   train_subset 训练样本上限，-1 表示用全部 60000  （默认 -1）
//   hidden       隐藏层神经元数         （默认 256）
//   optimizer    adam（默认）/ sgd
//
// 数据目录可由环境变量 MNIST_DIR 指定（默认 "data"），下面四个 IDX 文件需放进去：
//   train-images-idx3-ubyte.ubyte   train-labels-idx1-ubyte.ubyte
//   t10k-images-idx3-ubyte.ubyte    t10k-labels-idx1-ubyte.ubyte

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
// evaluate：在数据集上跑一遍预测，返回分类准确率（百分比）
//
// max_n > 0 时只评估前 max_n 条样本（用于训练中快速验证），
// max_n = -1 时评估全部。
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
// cmd_train：训练入口
//
// 流程：读参数 → 加载数据 → 建网络+优化器 → 多轮 epoch mini-batch 训练
//       → 每轮在测试子集上评估 → 训练完保存 model.bin → 在完整测试集上评估
//
// mini-batch 策略：每个样本 backward 一次把梯度累进 gW/gb，
// 一个 batch 跑完后 opt->step() 一次性更新参数，batch 内梯度相当于取平均。
// ---------------------------------------------------------------------------
static int cmd_train(int argc, char** argv) {
    // 解析命令行参数（带默认值）
    const int    epochs  = argc > 2 ? std::atoi(argv[2]) : 10;
    const int    batch   = argc > 3 ? std::atoi(argv[3]) : 64;
    const float  lr      = argc > 4 ? std::atof(argv[4]) : 0.001f;
    const int    subset  = argc > 5 ? std::atoi(argv[5]) : -1;
    const int    hidden  = argc > 6 ? std::atoi(argv[6]) : 256;
    const std::string opt_name = (argc > 7) ? argv[7] : "adam";

    // 数据目录（支持环境变量 MNIST_DIR 覆盖默认 "data"）
    const char* data_env = std::getenv("MNIST_DIR");
    const std::string data_dir = data_env ? data_env : "data";

    std::cout << "[config] epochs=" << epochs
              << " batch=" << batch
              << " lr=" << lr
              << " hidden=" << hidden
              << " optimizer=" << opt_name
              << " train_subset=" << subset
              << " data_dir=" << data_dir << "\n";

    // 训练集（subset = -1 时加载全部 60000 条）
    MnistData train_data;
    if (!load_idx_images(data_dir + "/train-images-idx3-ubyte.ubyte", train_data, subset)) return 1;
    if (!load_idx_labels(data_dir + "/train-labels-idx1-ubyte.ubyte", train_data, subset)) return 1;
    std::cout << "loaded " << train_data.images.size() << " training samples\n";

    // 训练中评估用的测试子集（2000 条，跑得快）
    MnistData test_subset;
    if (!load_idx_images(data_dir + "/t10k-images-idx3-ubyte.ubyte", test_subset, 2000)) return 1;
    if (!load_idx_labels(data_dir + "/t10k-labels-idx1-ubyte.ubyte", test_subset, 2000)) return 1;
    std::cout << "loaded " << test_subset.images.size() << " test samples (eval subset)\n";

    // 网络和优化器
    std::mt19937 rng(42);
    BPNet net(hidden, rng);

    std::unique_ptr<Optimizer> opt;
    if (opt_name == "sgd") {
        opt = std::unique_ptr<Optimizer>(new SGD(lr, 0.9f));
    } else {
        opt = std::unique_ptr<Optimizer>(new Adam(lr));
    }
    opt->first_step(net);  // 初始化优化器内部状态（Adam 的 m/v 向量）
    std::cout << "optimizer: " << opt->name() << "\n";

    // 训练样本索引（用于 shuffle）
    const int N = (int)train_data.images.size();
    std::vector<int> idx(N);
    for (int i = 0; i < N; ++i) idx[i] = i;

    const auto t_start = std::chrono::steady_clock::now();

    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(idx.begin(), idx.end(), rng);  // 每轮打乱顺序
        double ep_loss = 0.0;
        int    ep_correct = 0;
        const auto t0 = std::chrono::steady_clock::now();

        for (int b0 = 0; b0 < N; b0 += batch) {
            const int b1 = std::min(N, b0 + batch);
            net.zero_grad();  // 梯度在 batch 内累积，先清零

            double bl_loss = 0.0;
            for (int bi = b0; bi < b1; ++bi) {
                const int i = idx[bi];
                bl_loss += net.forward(train_data.images[i], train_data.labels[i]);
                net.backward();  // 梯度累积到 gW/gb

                // 顺便统计本 batch 的正确预测数
                int pred = 0;
                float best = net.probs[0];
                for (int k = 1; k < 10; ++k) {
                    if (net.probs[k] > best) { best = net.probs[k]; pred = k; }
                }
                if (pred == train_data.labels[i]) ++ep_correct;
            }

            opt->step(net);  // 一次参数更新
            ep_loss += bl_loss;

            // 每 50 个 batch 在同行刷一次进度（\r 覆盖）
            if (((b1 / batch) % 50) == 0) {
                std::cout << "  ep " << (ep + 1) << "  batch " << (b1 / batch)
                          << "/" << ((N + batch - 1) / batch)
                          << "  avg_loss=" << (bl_loss / (b1 - b0)) << "\r" << std::flush;
            }
        }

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

    save_model(net, "model.bin");

    // 训练完用完整测试集（10000 条）评估一次
    std::cout << "\n[final] full test set evaluation\n";
    MnistData test_full;
    if (!load_idx_images(data_dir + "/t10k-images-idx3-ubyte.ubyte", test_full, -1)) return 1;
    if (!load_idx_labels(data_dir + "/t10k-labels-idx1-ubyte.ubyte", test_full, -1)) return 1;
    evaluate(net, test_full);
    return 0;
}

// ---------------------------------------------------------------------------
// cmd_test：测试入口
//
// 加载已保存的模型，在完整测试集上评估准确率。hidden 必须与训练时一致。
// ---------------------------------------------------------------------------
static int cmd_test(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " test <model.bin> [hidden]\n";
        return 1;
    }
    const char* data_env = std::getenv("MNIST_DIR");
    const std::string data_dir = data_env ? data_env : "data";
    const int hidden = (argc > 3) ? std::atoi(argv[3]) : 256;

    // 先按 hidden 建好网络结构，再把保存的参数灌进去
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
// main：分发 train / test
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "train";
    if (cmd == "test")  return cmd_test(argc, argv);
    if (cmd == "train") return cmd_train(argc, argv);
    std::cerr << "usage: " << argv[0] << " [train|test] ...\n";
    return 1;
}

// train.cpp - 在 MNIST 数据集上训练和评估 3 层卷积 CNN。
//
// 用法：
//   ./cnn_mnist train [epochs] [batch_size] [lr] [train_subset] [opt]
//   ./cnn_mnist test  <model.bin>
//   opt: adam（默认）/ sgd / sgdm
//
// 数据目录可通过环境变量 MNIST_DIR 指定（默认 "data"）。
// 程序从该目录下读取四个 IDX 格式文件：

#include "tensor.h"
#include "mnist_loader.h"
#include "cnn.h"

#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <fstream>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstdlib>

using namespace cnn;

// ---------------------------------------------------------------------------
// 模型序列化：采用简明的二进制格式（size + float 数组）。
// 各参数按 CnnNet 中各层 params() 的注册顺序依次写入，读取时保持一致。
// 格式：每个向量 = 4 字节长度(int) + n × 4 字节(float)
//       依次写入 c1.W, c1.b, c2.W, c2.b, c3.W, c3.b, fc.W, fc.b
// ---------------------------------------------------------------------------
namespace {

struct ModelBlob {
    std::vector<float> c1_W, c1_b;
    std::vector<float> c2_W, c2_b;
    std::vector<float> c3_W, c3_b;
    std::vector<float> fc_W, fc_b;
};

void write_vec(std::ostream& os, const std::vector<float>& v) {
    const int n = static_cast<int>(v.size());
    os.write(reinterpret_cast<const char*>(&n), sizeof(int));
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()),
                        static_cast<std::streamsize>(v.size() * sizeof(float)));
}

void read_vec(std::istream& is, std::vector<float>& v) {
    int n = 0;
    is.read(reinterpret_cast<char*>(&n), sizeof(int));
    if (!is || n < 0) { std::cerr << "[model] bad blob\n"; std::exit(1); }
    v.assign(static_cast<std::size_t>(n), 0.f);
    if (n > 0) is.read(reinterpret_cast<char*>(v.data()),
                       static_cast<std::streamsize>(v.size() * sizeof(float)));
}

void save_model(const CnnNet& net, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { std::cerr << "[model] cannot open " << path << " for write\n"; std::exit(1); }
    write_vec(f, net.c1.W); write_vec(f, net.c1.b);
    write_vec(f, net.c2.W); write_vec(f, net.c2.b);
    write_vec(f, net.c3.W); write_vec(f, net.c3.b);
    write_vec(f, net.fc.W); write_vec(f, net.fc.b);
    std::cout << "[model] saved -> " << path << "\n";
}

void load_model(CnnNet& net, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "[model] cannot open " << path << "\n"; std::exit(1); }
    read_vec(f, net.c1.W); read_vec(f, net.c1.b);
    read_vec(f, net.c2.W); read_vec(f, net.c2.b);
    read_vec(f, net.c3.W); read_vec(f, net.c3.b);
    read_vec(f, net.fc.W); read_vec(f, net.fc.b);
    std::cout << "[model] loaded " << path << "\n";
}

} // namespace

// ---------------------------------------------------------------------------
// 数据加载辅助函数：将同一批图片和标签加载到同一个 MnistData 结构中。
// load_idx_images() 读取像素数据（归一化到 [0,1]），load_idx_labels() 读取标签。
// limit > 0 时最多加载 limit 条（用于快速调试）；默认 -1 加载全部。
// out.images 和 out.labels 一一对应，长度必须相等。
// ---------------------------------------------------------------------------
static bool load_split(const std::string& data_dir,
                       const std::string& img_name,
                       const std::string& lab_name,
                       int limit, MnistData& out) {
    if (!load_idx_images(data_dir + "/" + img_name, out, limit)) return false;
    if (!load_idx_labels(data_dir + "/" + lab_name, out, limit)) return false;
    if (out.images.size() != out.labels.size()) {
        std::cerr << "[load] size mismatch: images=" << out.images.size()
                  << " labels=" << out.labels.size() << "\n";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 评估函数：仅做前向传播，不更新参数。
// 遍历 data 中的样本，取 softmax 概率最大的类别作为预测，与真实标签比较。
// max_n > 0 时仅评估前 max_n 个样本（用于训练中间快速验证）。
// 返回值：准确率，范围 [0, 100]（百分比）。
// ---------------------------------------------------------------------------
static float evaluate(CnnNet& net, const MnistData& data, int max_n = -1) {
    const int n = (max_n > 0 && max_n < (int)data.images.size())
                  ? max_n : (int)data.images.size();
    int correct = 0;
    double loss_sum = 0.0;
    // 逐样本前向传播，统计正确预测数和累计损失
    for (int i = 0; i < n; ++i) {
        // forward_logits 返回 10 个未经 softmax 的分数（logits）
        Tensor logits = net.forward_logits(data.images[i]);
        net.sce.forward(logits);  // 计算 softmax，缓存概率分布
        loss_sum += net.sce.loss(data.labels[i]);  // 交叉熵损失
        // 找概率最大的类别作为预测
        int pred = 0;
        float best = net.sce.probs.data[0];
        for (int k = 1; k < 10; ++k) {
            if (net.sce.probs.data[k] > best) {
                best = net.sce.probs.data[k];
                pred = k;
            }
        }
        if (pred == data.labels[i]) ++correct;
    }
    const float acc = 100.f * static_cast<float>(correct) / static_cast<float>(n);
    std::cout << "  eval: " << correct << "/" << n
              << "  acc=" << acc << "%"
              << "  loss=" << (loss_sum / n) << "\n";
    return acc;
}

// ---------------------------------------------------------------------------
// 训练入口：从命令行参数读取超参数，加载数据集，构建网络，注册优化器，
//          执行多轮 epoch 训练，每轮后评估测试集准确率。
// 参数说明：
//   argv[2] epochs    - 训练轮数，默认 3
//   argv[3] batch     - mini-batch 大小，默认 64
//   argv[4] lr        - 学习率，默认 0.05
//   argv[5] subset    - 训练子集大小，默认 -1（使用全部 60000 条）；正值时仅使用前 subset 条
//   argv[6] opt       - 优化器类型：adam（默认）/ sgd / sgdm
// 训练结束后自动保存模型到 model.bin，并在完整测试集（10000 条）上做最终评估。
// ---------------------------------------------------------------------------
static int cmd_train(int argc, char** argv) {
    const int    epochs = argc > 2 ? std::atoi(argv[2]) : 3;
    const int    batch  = argc > 3 ? std::atoi(argv[3]) : 64;
    const float  lr     = argc > 4 ? std::atof(argv[4]) : 0.05f;
    const int    subset = argc > 5 ? std::atoi(argv[5]) : -1;
    const std::string opt_name = argc > 6 ? argv[6] : "adam";

    const char* data_env = std::getenv("MNIST_DIR");
    const std::string data_dir = data_env ? data_env : "data";

    std::cout << "[config] epochs=" << epochs
              << " batch=" << batch
              << " lr=" << lr
              << " train_subset=" << subset
              << " opt=" << opt_name
              << " data_dir=" << data_dir << "\n";

    MnistData train_data;
    // 加载训练集，subset 控制加载数量（-1 表示全部 60000 条）
    if (!load_split(data_dir, "train-images-idx3-ubyte.ubyte",
                    "train-labels-idx1-ubyte.ubyte", subset, train_data)) return 1;
    std::cout << "loaded " << train_data.images.size() << " training samples\n";

    // 加载测试集（仅 10000 条），训练过程中用于快速验证泛化能力
    MnistData test_subset;
    if (!load_split(data_dir, "t10k-images-idx3-ubyte.ubyte",
                    "t10k-labels-idx1-ubyte.ubyte", 2000, test_subset)) return 1;
    std::cout << "loaded " << test_subset.images.size() << " test samples (eval subset)\n";

    // 构建 CNN 网络，所有权重由构造函数中的 He 初始化分配随机值
    std::mt19937 rng(42);
    CnnNet net(rng);
    // 根据 opt 参数选择优化器并注册网络全部可学习参数（权重+偏置）
    bool use_adam = (opt_name == "adam");
    bool use_sgdm = (opt_name == "sgdm");
    const float sgdm_momentum = 0.9f;
    AdamOptimizer adam;
    SGDOptimizer sgd;
    if (use_adam) {
        net.register_params_adam(adam);
    } else {
        net.register_params_sgd(sgd);
    }

    const int N = static_cast<int>(train_data.images.size());
    std::vector<int> idx(N);
    for (int i = 0; i < N; ++i) idx[i] = i;  // 创建索引数组，用于打乱数据顺序

    const auto t_start = std::chrono::steady_clock::now();
    for (int ep = 0; ep < epochs; ++ep) {
        // 每轮开始前打乱训练数据顺序，避免模型按原始顺序记忆样本
        std::shuffle(idx.begin(), idx.end(), rng);
        double ep_loss = 0.0;
        int    ep_correct = 0;
        const auto t0 = std::chrono::steady_clock::now();

        // mini-batch 循环：将训练集划分成多个 batch
        for (int b0 = 0; b0 < N; b0 += batch) {
            // b0: 当前 batch 起始索引, b1: 结束索引, bs: batch 大小（末尾 batch 可能小于 batch）
            const int b1 = std::min(N, b0 + batch);
            const int bs = b1 - b0;
            double bl_sum = 0.0;
            // 逐样本前向+反向传播，在各自梯度缓冲区中累积梯度
            for (int bi = b0; bi < b1; ++bi) {
                const int i = idx[bi];  // 用打乱后的索引取样本
                const float l = net.forward_loss(train_data.images[i],
                                                 train_data.labels[i]);
                bl_sum += l;
                net.backward_sample();  // 计算梯度并累积到 gW/gb

                // 统计训练准确率（仅记录，不参与训练）
                int pred = 0;
                float best = net.sce.probs.data[0];
                for (int k = 1; k < 10; ++k) {
                    if (net.sce.probs.data[k] > best) {
                        best = net.sce.probs.data[k];
                        pred = k;
                    }
                }
                if (pred == train_data.labels[i]) ++ep_correct;
            }
            // 当前 batch 所有样本的梯度已累积完毕，执行一次参数更新
            if (use_adam) {
                net.adam_step(adam, lr, bs);
            } else if (use_sgdm) {
                net.sgdm_step(sgd, lr, bs, sgdm_momentum);
            } else {
                net.sgd_step(sgd, lr, bs);
            }
            ep_loss += bl_sum;
            // 每 50 个 batch 输出一次进度（\r 覆盖同一行）
            if (((b1 / batch) % 50) == 0) {
                std::cout << "  ep " << (ep + 1) << "  batch " << b1 / batch
                          << "/" << ((N + batch - 1) / batch)
                          << "  avg_batch_loss=" << (bl_sum / bs) << "\r"
                          << std::flush;
            }
        }

        const double sec = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - t0).count();
        // 输出本轮训练统计：平均损失、训练准确率、耗时
        std::cout << "\n[epoch " << (ep + 1) << "/" << epochs
                  << "] loss=" << (ep_loss / N)
                  << " train_acc=" << (100.0 * ep_correct / N) << "%"
                  << "  (" << sec << " s)\n";
        std::cout << "[eval on test subset]\n";
        evaluate(net, test_subset);  // 在测试子集上评估，观察泛化能力
    }
    const double total_sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start).count();
    std::cout << "[total] " << total_sec << " s\n";

    save_model(net, "model.bin");
    std::cout << "\n[final] full test set evaluation\n";
    MnistData test_full;
    if (!load_split(data_dir, "t10k-images-idx3-ubyte.ubyte",
                    "t10k-labels-idx1-ubyte.ubyte", -1, test_full)) return 1;
    evaluate(net, test_full);
    return 0;
}

// ---------------------------------------------------------------------------
// 测试入口：加载保存的模型文件（跳过初始化），在完整测试集上评估并输出准确率。
// 用于训练完成后验证模型的真实泛化性能。
// ---------------------------------------------------------------------------
static int cmd_test(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: " << argv[0] << " test <model.bin>\n"; return 1; }
    const char* data_env = std::getenv("MNIST_DIR");
    const std::string data_dir = data_env ? data_env : "data";

    std::mt19937 rng(0);
    CnnNet net(rng);
    load_model(net, argv[2]);

    MnistData test_data;
    if (!load_split(data_dir, "t10k-images-idx3-ubyte.ubyte",
                    "t10k-labels-idx1-ubyte.ubyte", -1, test_data)) return 1;
    std::cout << "test set: " << test_data.images.size() << " images\n";
    evaluate(net, test_data);
    return 0;
}

int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "train";
    // train: 加载 MNIST 训练数据，构建 CNN，训练并保存模型
    // test:  加载已保存的 model.bin，在完整测试集上评估准确率
    if (cmd == "test") return cmd_test(argc, argv);
    if (cmd == "train") return cmd_train(argc, argv);
    std::cerr << "usage: " << argv[0] << " [train|test] ...\n";
    return 1;
}

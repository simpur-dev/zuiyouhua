#pragma once

#include "tensor.h"
#include <vector>
#include <utility>
#include <random>
#include <cmath>
#include <algorithm>
#include <fstream>

namespace bp {

// ---------------------------------------------------------------------------
// 激活函数
// ---------------------------------------------------------------------------

// tanh 激活函数
inline float tanh_fast(float x) { return std::tanh(x); }

// ---------------------------------------------------------------------------
// 全连接层（线性层）: y = W·x + b
//
// 参数说明:
//   W: 权重矩阵，行主序存储，形状 [out_dim, in_dim]
//   b: 偏置向量，长度 out_dim
//   gW/gb: 梯度（累积形式，用于 mini-batch）
//   x: 前向传播时缓存的输入（反向传播时计算梯度用）
// ---------------------------------------------------------------------------
struct Linear {
    int in_dim, out_dim;
    std::vector<float> W;   // [out_dim, in_dim]
    std::vector<float> b;   // [out_dim]
    std::vector<float> gW;  // W 的梯度
    std::vector<float> gb;  // b 的梯度
    std::vector<float> x;   // 前向传播时缓存的输入

    Linear(int in_d, int out_d, std::mt19937& rng)
        : in_dim(in_d), out_dim(out_d),
          W((std::size_t)out_d * in_d),
          b((std::size_t)out_d, 0.f),
          gW((std::size_t)out_d * in_d, 0.f),
          gb((std::size_t)out_d, 0.f),
          x((std::size_t)in_d) {
        // 使用 LeCun 均匀初始化，权重范围 [-sqrt(1.5/in_dim), sqrt(1.5/in_dim)]
        lecun_init_small(W, in_d, rng);
    }

    // 前向传播: y = W·x + b
    std::vector<float> forward(const std::vector<float>& input) {
        x = input;
        std::vector<float> y(out_dim, 0.f);
        for (int o = 0; o < out_dim; ++o) {
            float s = b[(std::size_t)o];
            for (int i = 0; i < in_dim; ++i)
                s += W[(std::size_t)o * in_dim + i] * x[(std::size_t)i];
            y[(std::size_t)o] = s;
        }
        return y;
    }

    // 反向传播: 根据上游梯度计算参数梯度并回传
    //   grad_out: 上游传来的梯度（对 loss 的偏导）
    //   返回值: 输入 x 的梯度 grad_in
    std::vector<float> backward(const std::vector<float>& grad_out) {
        // 计算参数梯度: gW += grad_out * x^T, gb += grad_out
        for (int o = 0; o < out_dim; ++o) {
            const float go = grad_out[(std::size_t)o];
            gb[(std::size_t)o] += go;
            for (int i = 0; i < in_dim; ++i)
                gW[(std::size_t)o * in_dim + i] += go * x[(std::size_t)i];
        }
        // 回传梯度: grad_in = W^T · grad_out
        std::vector<float> grad_in(in_dim, 0.f);
        for (int i = 0; i < in_dim; ++i) {
            float s = 0.f;
            for (int o = 0; o < out_dim; ++o)
                s += grad_out[(std::size_t)o] * W[(std::size_t)o * in_dim + i];
            grad_in[(std::size_t)i] = s;
        }
        return grad_in;
    }

    // 梯度清零（每个 batch 开始前调用）
    void zero_grad() {
        std::fill(gW.begin(), gW.end(), 0.f);
        std::fill(gb.begin(), gb.end(), 0.f);
    }
};

// ---------------------------------------------------------------------------
// BP 神经网络: 3 层 MLP
//   输入层 784 (28×28 图像展平)
//   -> 隐藏层 (tanh 激活)
//   -> 输出层 10 (softmax + 交叉熵 loss)
// ---------------------------------------------------------------------------
struct BPNet {
    int hidden_size;
    Linear fc1;   // 784 -> hidden_size
    Linear fc2;   // hidden_size -> 10

    // 前向传播中间变量（用于反向传播）
    std::vector<float> a1, h1, a2, probs;
    int label = -1;  // 当前样本的真实标签

    BPNet(int hidden, std::mt19937& rng)
        : hidden_size(hidden), fc1(784, hidden, rng), fc2(hidden, 10, rng) {
        a1.resize(hidden); h1.resize(hidden); a2.resize(10); probs.resize(10);
    }

    // 前向传播 + loss 计算
    //   input: 784 维输入向量
    //   y: 真实标签 [0,9]
    //   返回值: cross-entropy loss
    float forward(const std::vector<float>& input, int y) {
        // 第一层: 线性变换
        a1 = fc1.forward(input);
        // 隐藏层激活函数: tanh
        for (int i = 0; i < hidden_size; ++i) h1[(std::size_t)i] = tanh_fast(a1[(std::size_t)i]);
        // 第二层: 线性变换
        a2 = fc2.forward(h1);

        // Softmax (数值稳定版本: 减去最大值)
        float max_v = -1e30f;
        for (float v : a2) if (v > max_v) max_v = v;
        float sum = 0.f;
        for (int i = 0; i < 10; ++i) {
            probs[(std::size_t)i] = std::exp(a2[(std::size_t)i] - max_v);
            sum += probs[(std::size_t)i];
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < 10; ++i) probs[(std::size_t)i] *= inv;

        label = y;
        float p = probs[(std::size_t)y];
        if (p < 1e-12f) p = 1e-12f;  // 防止 log(0)
        return -std::log(p);  // 交叉熵 loss
    }

    // 反向传播
    //   假设前向传播已经调用过 forward()，使用其缓存的 probs/h1/a2 等
    void backward() {
        // softmax + cross-entropy 的梯度: grad_logits = probs - one_hot(label)
        std::vector<float> grad_logits(10);
        for (int i = 0; i < 10; ++i) grad_logits[(std::size_t)i] = probs[(std::size_t)i];
        grad_logits[(std::size_t)label] -= 1.0f;

        // 第二层反向传播
        std::vector<float> grad_h1 = fc2.backward(grad_logits);

        // tanh 激活的梯度: grad_a1 = grad_h1 * (1 - tanh^2(a1))
        std::vector<float> grad_a1(hidden_size);
        for (int i = 0; i < hidden_size; ++i)
            grad_a1[(std::size_t)i] = grad_h1[(std::size_t)i] * (1.0f - h1[(std::size_t)i] * h1[(std::size_t)i]);

        // 第一层反向传播
        fc1.backward(grad_a1);
    }

    // 推理（不使用梯度）
    //   返回值: 预测的类别编号 [0,9]
    int predict(const std::vector<float>& input) {
        std::vector<float> a = fc1.forward(input);
        std::vector<float> h(hidden_size);
        for (int i = 0; i < hidden_size; ++i) h[(std::size_t)i] = tanh_fast(a[(std::size_t)i]);
        std::vector<float> logits = fc2.forward(h);
        float max_v = logits[0];
        int best = 0;
        for (int i = 1; i < 10; ++i) {
            if (logits[(std::size_t)i] > max_v) {
                max_v = logits[(std::size_t)i];
                best = i;
            }
        }
        return best;
    }

    // 清零所有层的梯度
    void zero_grad() { fc1.zero_grad(); fc2.zero_grad(); }
};

// ---------------------------------------------------------------------------
// 优化器基类
// ---------------------------------------------------------------------------
struct Optimizer {
    virtual ~Optimizer() = default;
    // first_step: 首次调用时初始化动量等状态
    virtual void first_step(BPNet& /*net*/) {}
    // step: 执行一次参数更新
    virtual void step(BPNet& net) = 0;
    // name: 返回优化器名称
    virtual const char* name() const = 0;
};

// ---------------------------------------------------------------------------
// SGD 优化器（带动量）
//
// 更新公式: v = momentum * v - lr * grad
//          w = w + v
// ---------------------------------------------------------------------------
struct SGD : Optimizer {
    float lr, momentum;
    // 动量缓存: 对应 fc1.W, fc1.b, fc2.W, fc2.b
    std::vector<float> vW1, vb1, vW2, vb2;

    SGD(float learning_rate = 0.5f, float mom = 0.9f)
        : lr(learning_rate), momentum(mom) {}

    const char* name() const override { return "SGD"; }

    // 初始化动量向量
    void first_step(BPNet& net) override {
        vW1.assign(net.fc1.W.size(), 0.f);
        vb1.assign(net.fc1.b.size(), 0.f);
        vW2.assign(net.fc2.W.size(), 0.f);
        vb2.assign(net.fc2.b.size(), 0.f);
    }

    // 执行一次 SGD+momentum 更新
    void step(BPNet& net) override {
        auto upd = [&](std::vector<float>& w, std::vector<float>& v,
                       const std::vector<float>& g, float l, float m) {
            for (std::size_t i = 0; i < g.size(); ++i) {
                v[i] = m * v[i] - l * g[i];
                w[i] += v[i];
            }
        };
        upd(net.fc1.W, vW1, net.fc1.gW, lr, momentum);
        upd(net.fc1.b, vb1, net.fc1.gb, lr, momentum);
        upd(net.fc2.W, vW2, net.fc2.gW, lr, momentum);
        upd(net.fc2.b, vb2, net.fc2.gb, lr, momentum);
    }
};

// ---------------------------------------------------------------------------
// Adam 优化器
//
// 参数:
//   lr: 学习率 (default: 0.001)
//   beta1, beta2: 矩估计的指数衰减率 (default: 0.9, 0.999)
//   eps: 防止除零的小量 (default: 1e-8)
//
// 更新公式:
//   m = beta1 * m + (1 - beta1) * grad        (一阶矩)
//   v = beta2 * v + (1 - beta2) * grad^2      (二阶矩)
//   m_hat = m / (1 - beta1^t)
//   v_hat = v / (1 - beta2^t)
//   w = w - lr * m_hat / (sqrt(v_hat) + eps)
// ---------------------------------------------------------------------------
struct Adam : Optimizer {
    float lr, beta1, beta2, eps;
    int t = 0;  // 已更新的步数（用于偏差校正）
    // 一阶/二阶矩估计: 对应 fc1.W, fc1.b, fc2.W, fc2.b
    std::vector<float> mW1, vW1, mb1, vb1;
    std::vector<float> mW2, vW2, mb2, vb2;

    Adam(float learning_rate = 0.001f)
        : lr(learning_rate), beta1(0.9f), beta2(0.999f), eps(1e-8f) {}

    const char* name() const override { return "Adam"; }

    // 初始化一阶/二阶矩向量
    void first_step(BPNet& net) override {
        mW1.assign(net.fc1.W.size(), 0.f); vW1.assign(net.fc1.W.size(), 0.f);
        mb1.assign(net.fc1.b.size(), 0.f); vb1.assign(net.fc1.b.size(), 0.f);
        mW2.assign(net.fc2.W.size(), 0.f); vW2.assign(net.fc2.W.size(), 0.f);
        mb2.assign(net.fc2.b.size(), 0.f); vb2.assign(net.fc2.b.size(), 0.f);
    }

    // 执行一次 Adam 更新
    void step(BPNet& net) override {
        ++t;
        // 偏差校正后的学习率
        float lr_t = lr * std::sqrt(1.0f - std::pow(beta2, t))
                          / (1.0f - std::pow(beta1, t));

        auto adam_upd = [&](std::vector<float>& w,
                           std::vector<float>& m, std::vector<float>& v,
                           const std::vector<float>& g) {
            for (std::size_t i = 0; i < g.size(); ++i) {
                m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
                v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
                w[i] -= lr_t * m[i] / (std::sqrt(v[i]) + eps);
            }
        };

        adam_upd(net.fc1.W, mW1, vW1, net.fc1.gW);
        adam_upd(net.fc1.b, mb1, vb1, net.fc1.gb);
        adam_upd(net.fc2.W, mW2, vW2, net.fc2.gW);
        adam_upd(net.fc2.b, mb2, vb2, net.fc2.gb);
    }
};

// ---------------------------------------------------------------------------
// 模型序列化（二进制格式）
// ---------------------------------------------------------------------------

// 将模型参数写入二进制文件
inline void save_model(const BPNet& net, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { std::cerr << "[model] cannot open " << path << " for write\n"; std::exit(1); }
    int hidden = net.hidden_size;
    f.write(reinterpret_cast<const char*>(&hidden), sizeof(int));
    auto write_vec = [&](const std::vector<float>& v) {
        int n = (int)v.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(int));
        f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)v.size() * sizeof(float));
    };
    write_vec(net.fc1.W); write_vec(net.fc1.b);
    write_vec(net.fc2.W); write_vec(net.fc2.b);
    std::cout << "[model] saved -> " << path << "\n";
}

// 从二进制文件加载模型参数
inline void load_model(BPNet& net, std::mt19937& /*rng*/, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "[model] cannot open " << path << "\n"; std::exit(1); }
    int hidden = 0;
    f.read(reinterpret_cast<char*>(&hidden), sizeof(int));
    if (hidden != net.hidden_size) {
        std::cerr << "[model] hidden size mismatch: file=" << hidden << " net=" << net.hidden_size << "\n";
        std::exit(1);
    }
    auto read_vec = [&](std::vector<float>& v) {
        int n = 0;
        f.read(reinterpret_cast<char*>(&n), sizeof(int));
        v.assign((std::size_t)n, 0.f);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)n * sizeof(float));
    };
    read_vec(net.fc1.W); read_vec(net.fc1.b);
    read_vec(net.fc2.W); read_vec(net.fc2.b);
    std::cout << "[model] loaded " << path << "\n";
}

} // namespace bp

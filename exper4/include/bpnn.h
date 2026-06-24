#pragma once
// bpnn.h — 3 层 BP 神经网络，纯 C++，无外部依赖。
//
// 结构：输入(784) -> fc1 -> tanh -> fc2 -> softmax -> cross-entropy
// 隐藏层宽度可配（默认 256）。
//
// 内容：
//   Linear      全连接层 y = W·x + b
//   BPNet       3 层 MLP
//   Optimizer   优化器基类
//   SGD         SGD + 动量
//   Adam        自适应矩估计
//   save/load   模型二进制存取

#include "tensor.h"
#include <vector>
#include <utility>
#include <random>
#include <cmath>
#include <algorithm>
#include <fstream>

namespace bp {

// tanh 激活。tanh 输出以 0 为中心，比 sigmoid 更利于梯度更新。
inline float tanh_fast(float x) { return std::tanh(x); }

// ---------------------------------------------------------------------------
// Linear：全连接层 y = W·x + b
//
// W 形状 [out_dim, in_dim]（行主序）。前向时把输入 x 缓存下来，
// 反向时用来算 gW = grad_out · x^T。
// ---------------------------------------------------------------------------
struct Linear {
    int in_dim, out_dim;
    std::vector<float> W;   // 权重 [out_dim, in_dim]
    std::vector<float> b;   // 偏置 [out_dim]
    std::vector<float> gW;  // W 的梯度（一个 batch 内累积）
    std::vector<float> gb;  // b 的梯度（一个 batch 内累积）
    std::vector<float> x;   // 前向时缓存的输入，反向时算 gW 用

    Linear(int in_d, int out_d, std::mt19937& rng)
        : in_dim(in_d), out_dim(out_d),
          W((std::size_t)out_d * in_d),
          b((std::size_t)out_d, 0.f),
          gW((std::size_t)out_d * in_d, 0.f),
          gb((std::size_t)out_d, 0.f),
          x((std::size_t)in_d) {
        // LeCun 小范围初始化：[-sqrt(1.5/in_dim), sqrt(1.5/in_dim)]
        lecun_init_small(W, in_d, rng);
    }

    // y_o = Σ_i W[o,i] * x_i + b_o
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

    // 反向：累加 gW、gb，再算 grad_in = W^T · grad_out 抛给上一层
    std::vector<float> backward(const std::vector<float>& grad_out) {
        for (int o = 0; o < out_dim; ++o) {
            const float go = grad_out[(std::size_t)o];
            gb[(std::size_t)o] += go;
            for (int i = 0; i < in_dim; ++i)
                gW[(std::size_t)o * in_dim + i] += go * x[(std::size_t)i];
        }
        std::vector<float> grad_in(in_dim, 0.f);
        for (int i = 0; i < in_dim; ++i) {
            float s = 0.f;
            for (int o = 0; o < out_dim; ++o)
                s += grad_out[(std::size_t)o] * W[(std::size_t)o * in_dim + i];
            grad_in[(std::size_t)i] = s;
        }
        return grad_in;
    }

    // 每个 batch 开头调一次
    void zero_grad() {
        std::fill(gW.begin(), gW.end(), 0.f);
        std::fill(gb.begin(), gb.end(), 0.f);
    }
};

// ---------------------------------------------------------------------------
// BPNet：3 层 BP 网络
//
// 前向：a1 = fc1(x); h1 = tanh(a1); a2 = fc2(h1); probs = softmax(a2)
//       loss = -log(probs[label])
// 反向：grad_logits = probs - onehot(label)
//       grad_h1 = fc2.backward(grad_logits)
//       grad_a1 = grad_h1 * (1 - h1^2)        // tanh 的导数
//       fc1.backward(grad_a1)
// ---------------------------------------------------------------------------
struct BPNet {
    int hidden_size;
    Linear fc1;   // 784 -> hidden_size
    Linear fc2;   // hidden_size -> 10

    // 前向中间量，反向时直接拿来用
    std::vector<float> a1, h1, a2, probs;
    int label = -1;  // 当前样本的真实标签

    BPNet(int hidden, std::mt19937& rng)
        : hidden_size(hidden), fc1(784, hidden, rng), fc2(hidden, 10, rng) {
        a1.resize(hidden); h1.resize(hidden); a2.resize(10); probs.resize(10);
    }

    // 前向 + 交叉熵损失。返回标量 loss，越大越差。
    float forward(const std::vector<float>& input, int y) {
        a1 = fc1.forward(input);
        for (int i = 0; i < hidden_size; ++i) h1[(std::size_t)i] = tanh_fast(a1[(std::size_t)i]);
        a2 = fc2.forward(h1);

        // softmax：先减最大值防 exp 溢出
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
        if (p < 1e-12f) p = 1e-12f;  // 防 log(0)
        return -std::log(p);
    }

    // 反向。调用前必须先 forward 一次。
    void backward() {
        // softmax + cross-entropy 的组合梯度就是 p - y（很简洁）
        std::vector<float> grad_logits(10);
        for (int i = 0; i < 10; ++i) grad_logits[(std::size_t)i] = probs[(std::size_t)i];
        grad_logits[(std::size_t)label] -= 1.0f;

        std::vector<float> grad_h1 = fc2.backward(grad_logits);

        // tanh'(x) = 1 - tanh^2(x)
        std::vector<float> grad_a1(hidden_size);
        for (int i = 0; i < hidden_size; ++i)
            grad_a1[(std::size_t)i] = grad_h1[(std::size_t)i] * (1.0f - h1[(std::size_t)i] * h1[(std::size_t)i]);

        fc1.backward(grad_a1);
    }

    // 推理：返回预测类别（0..9），不算梯度
    int predict(const std::vector<float>& input) {
        std::vector<float> a = fc1.forward(input);
        std::vector<float> h(hidden_size);
        for (int i = 0; i < hidden_size; ++i) h[(std::size_t)i] = tanh_fast(a[(std::size_t)i]);
        std::vector<float> logits = fc2.forward(h);
        // 取 logit 最大的那一类（等价于 softmax 最大）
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

    void zero_grad() { fc1.zero_grad(); fc2.zero_grad(); }
};

// ---------------------------------------------------------------------------
// Optimizer：优化器基类
//
// step(net)        一次参数更新
// first_step(net)  第一次 step 之前调一下，初始化内部状态（Adam 的 m/v）
// ---------------------------------------------------------------------------
struct Optimizer {
    virtual ~Optimizer() = default;
    virtual void first_step(BPNet& /*net*/) {}
    virtual void step(BPNet& net) = 0;
    virtual const char* name() const = 0;
};

// ---------------------------------------------------------------------------
// SGD + 动量：v = m·v - lr·g;  w += v
// ---------------------------------------------------------------------------
struct SGD : Optimizer {
    float lr, momentum;
    std::vector<float> vW1, vb1, vW2, vb2;  // 动量向量，与 W1/b1/W2/b2 同形

    SGD(float learning_rate = 0.5f, float mom = 0.9f)
        : lr(learning_rate), momentum(mom) {}

    const char* name() const override { return "SGD"; }

    void first_step(BPNet& net) override {
        vW1.assign(net.fc1.W.size(), 0.f);
        vb1.assign(net.fc1.b.size(), 0.f);
        vW2.assign(net.fc2.W.size(), 0.f);
        vb2.assign(net.fc2.b.size(), 0.f);
    }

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
// Adam：自适应矩估计
//   m = β1·m + (1-β1)·g
//   v = β2·v + (1-β2)·g²
//   m̂ = m/(1-β1^t);  v̂ = v/(1-β2^t)        // 偏差校正
//   w -= lr · m̂ / (√v̂ + eps)
// 参考：Kingma & Ba, 2014.
// ---------------------------------------------------------------------------
struct Adam : Optimizer {
    float lr, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    int t = 0;  // 已更新步数
    std::vector<float> mW1, vW1, mb1, vb1;
    std::vector<float> mW2, vW2, mb2, vb2;

    Adam(float learning_rate = 0.001f) : lr(learning_rate) {}

    const char* name() const override { return "Adam"; }

    void first_step(BPNet& net) override {
        mW1.assign(net.fc1.W.size(), 0.f); vW1.assign(net.fc1.W.size(), 0.f);
        mb1.assign(net.fc1.b.size(), 0.f); vb1.assign(net.fc1.b.size(), 0.f);
        mW2.assign(net.fc2.W.size(), 0.f); vW2.assign(net.fc2.W.size(), 0.f);
        mb2.assign(net.fc2.b.size(), 0.f); vb2.assign(net.fc2.b.size(), 0.f);
    }

    void step(BPNet& net) override {
        ++t;
        // 偏差校正后的有效学习率（初期 m、v 偏零，要放大）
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
// 模型序列化（二进制，无分隔符连续写）
//   [hidden (int32)] [len (int32)] [data (float[])] × 4
// 加载时 hidden 必须匹配，否则报错。
// ---------------------------------------------------------------------------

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

// rng 是占位参数，只为和别的接口统一，调用方传啥都行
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

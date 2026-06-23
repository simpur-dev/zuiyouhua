#pragma once
// CNN 模型：3 层卷积（ReLU + MaxPool）+ 1 层全连接输出 10 个神经元，Softmax 交叉熵损失训练。
//
// 网络结构：
//   输入  (1,  28, 28)
//   -> 卷积 1->8,  3x3, pad=1   -> (8,  28, 28)
//   -> ReLU
//   -> 最大池化 2x2              -> (8,  14, 14)
//   -> 卷积 8->16, 3x3, pad=1   -> (16, 14, 14)
//   -> ReLU
//   -> 最大池化 2x2              -> (16, 7,  7)
//   -> 卷积 16->32, 3x3, pad=1  -> (32, 7,  7)
//   -> ReLU
//   -> 最大池化 2x2              -> (32, 3,  3)
//   -> 展平                    -> 288 (= 32*3*3)
//   -> 全连接 288 -> 10
//   -> Softmax + 交叉熵
//
// 优化器：Adam (beta1=0.9, beta2=0.999, eps=1e-8)
// 三层卷积 + 全连接输出 10 类，适配实验要求。

#include "tensor.h"
#include "layers.h"
#include <vector>
#include <random>
#include <cmath>

namespace cnn {

// ----------------- SGD 优化器 -----------------
// 参数更新公式：w = w - lr * (grad + weight_decay*w)，支持动量加速。
// 提供两种更新方式：step()（带 weight_decay）和 step_momentum()（不带 weight_decay）。
class SGDOptimizer {
public:
    SGDOptimizer(float lr = 0.01f, float momentum = 0.0f, float weight_decay = 0.0f)
        : lr_(lr), momentum_(momentum), weight_decay_(weight_decay) {}

    void register_param(float* w, float* g, std::size_t size) {
        for (const auto& pr : registered_) {
            if (pr.w == w) return;
        }
        registered_.push_back({w, g, size});
        v_.push_back(std::vector<float>(size, 0.f));
    }

    void step(float lr, int batch_size) {
        const float effective_lr = lr;  // 使用传入的学习率
        const float g_scale = 1.f / static_cast<float>(batch_size);  // 累积梯度除以 batch_size，取平均梯度
        for (std::size_t pid = 0; pid < registered_.size(); ++pid) {
            const auto& pr = registered_[pid];
            std::vector<float>& v = v_[pid];
            for (std::size_t i = 0; i < pr.size; ++i) {
                float grad = pr.g[i] * g_scale;
                if (weight_decay_ > 0.f)
                    grad += weight_decay_ * pr.w[i];
                if (momentum_ > 0.f) {
                    v[i] = momentum_ * v[i] + grad;
                    pr.w[i] -= effective_lr * v[i];
                } else {
                    pr.w[i] -= effective_lr * grad;
                }
            }
        }
    }

    // 支持在调用时指定 momentum 的更新
    void step_momentum(float lr, int batch_size, float momentum) {
        const float g_scale = 1.f / static_cast<float>(batch_size);
        for (std::size_t pid = 0; pid < registered_.size(); ++pid) {
            const auto& pr = registered_[pid];
            std::vector<float>& v = v_[pid];
            for (std::size_t i = 0; i < pr.size; ++i) {
                float grad = pr.g[i] * g_scale;
                v[i] = momentum * v[i] + grad;
                pr.w[i] -= lr * v[i];
            }
        }
    }

    void clear() {
        registered_.clear();
        v_.clear();
    }

private:
    struct ParamRef { float* w; float* g; std::size_t size; };
    std::vector<ParamRef> registered_;
    std::vector<std::vector<float>> v_;  // 动量 velocity
    float lr_;
    float momentum_;
    float weight_decay_;
};

// ----------------- Adam 优化器 -----------------
// 管理网络中每个参数张量的一阶矩估计（m）和二阶矩估计（v）。
// 优化器状态在 batch 之间保持，只有步数 t 需要递增。
class AdamOptimizer {
public:
    // beta1, beta2: 矩估计的指数衰减率。
    // eps: 防止除零的小常数。
    AdamOptimizer(float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f)
        : beta1_(beta1), beta2_(beta2), eps_(eps), t_(0) {}

    // 注册权重张量及其梯度张量。两个指针在对象生命周期内必须保持有效。
    // 首次注册时创建并初始化对应的 m/v 向量。
    void register_param(float* w, float* g, std::size_t size) {
        // 防御性检查：已注册则跳过。
        for (const auto& pr : registered_) {
            if (pr.w == w) return;  // 已注册
        }
        registered_.push_back({w, g, size});
        m_.push_back(std::vector<float>(size, 0.f));
        v_.push_back(std::vector<float>(size, 0.f));
    }

    // 使用当前梯度值执行一次 Adam 更新。
    // lr: 基础学习率（默认 0.001）。
    // batch_size: 用于在更新前对累积梯度求平均。
    void step(float lr, int batch_size) {
        ++t_;
        const float lr_t = lr * std::sqrt(1.f - std::pow(beta2_, t_))
                         / (1.f - std::pow(beta1_, t_));
        const float g_scale = 1.f / static_cast<float>(batch_size);

        for (std::size_t pid = 0; pid < registered_.size(); ++pid) {
            const auto& pr = registered_[pid];
            std::vector<float>& m = m_[pid];
            std::vector<float>& v = v_[pid];

            for (std::size_t i = 0; i < pr.size; ++i) {
                // 梯度在 batch 上累积为均值梯度，这里还原为原始梯度再进行 Adam 校正。
                float grad = pr.g[i] * g_scale;

                // 一阶矩估计：m_t = beta1 * m_{t-1} + (1-beta1) * grad
                m[i] = beta1_ * m[i] + (1.f - beta1_) * grad;

                // 二阶矩估计：v_t = beta2 * v_{t-1} + (1-beta2) * grad^2
                v[i] = beta2_ * v[i] + (1.f - beta2_) * grad * grad;

                // 参数更新：w_t = w_{t-1} - lr_t * m_t / (sqrt(v_t) + eps)
                float denom = std::sqrt(v[i]) + eps_;
                pr.w[i] -= lr_t * m[i] / denom;
            }
        }
    }

    // 清空所有注册的参数和优化器状态。
    void clear() {
        registered_.clear();
        m_.clear();
        v_.clear();
        t_ = 0;
    }

private:
    struct ParamRef {
        float* w;
        float* g;
        std::size_t size;
    };

    float beta1_;
    float beta2_;
    float eps_;
    int t_;

    std::vector<ParamRef> registered_;
    std::vector<std::vector<float>> m_;  // 一阶矩估计
    std::vector<std::vector<float>> v_;  // 二阶矩估计
};

// ----------------- CNN 网络 -----------------
class CnnNet {
public:
    Conv2D        c1, c2, c3;
    ReLU          r1, r2, r3;
    MaxPool2x2    p1, p2, p3;
    Flatten       flat;
    Linear        fc;
    SoftmaxCrossEntropy sce;

    CnnNet(std::mt19937& rng)
        : c1(1,  8,  3, 1, rng),
          c2(8, 16, 3, 1, rng),
          c3(16, 32, 3, 1, rng),
          fc(32 * 3 * 3, 10, rng) {}

    // 将所有参数注册到 Adam 优化器。
    void register_params_adam(AdamOptimizer& opt) {
        for (const auto& pr : c1.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
        for (const auto& pr : c2.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
        for (const auto& pr : c3.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
        for (const auto& pr : fc.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
    }

    // 将所有参数注册到 SGD 优化器。
    void register_params_sgd(SGDOptimizer& opt) {
        for (const auto& pr : c1.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
        for (const auto& pr : c2.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
        for (const auto& pr : c3.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
        for (const auto& pr : fc.params()) opt.register_param(pr.first->data(), pr.second->data(), pr.first->size());
    }

    // 前向传播，返回 softmax 之前的 logits (1,1,10)。
    Tensor forward_logits(const Tensor& x) {
        Tensor a = c1.forward(x);
        a = r1.forward(a);
        a = p1.forward(a);
        a = c2.forward(a);
        a = r2.forward(a);
        a = p2.forward(a);
        a = c3.forward(a);
        a = r3.forward(a);
        a = p3.forward(a);
        a = flat.forward(a);
        return fc.forward(a);
    }

    // 前向 + softmax + 交叉熵，返回损失值。
    float forward_loss(const Tensor& x, int label) {
        Tensor logits = forward_logits(x);
        sce.forward(logits);
        return sce.loss(label);
    }

    // Adam 更新：执行 Adam 参数更新，然后清空所有梯度缓冲区。
    void adam_step(AdamOptimizer& adam, float lr, int batch_size) {
        adam.step(lr, batch_size);
        c1.zero_grad();
        c2.zero_grad();
        c3.zero_grad();
        fc.zero_grad();
    }

    // SGD 更新：执行 SGD 参数更新，然后清空所有梯度缓冲区。
    void sgd_step(SGDOptimizer& sgd, float lr, int batch_size) {
        sgd.step(lr, batch_size);
        c1.zero_grad();
        c2.zero_grad();
        c3.zero_grad();
        fc.zero_grad();
    }

    // SGDM 更新：支持传入自定义 momentum，然后清空所有梯度缓冲区。
    void sgdm_step(SGDOptimizer& sgd, float lr, int batch_size, float momentum) {
        sgd.step_momentum(lr, batch_size, momentum);
        c1.zero_grad();
        c2.zero_grad();
        c3.zero_grad();
        fc.zero_grad();
    }

    // 单样本反向传播。在每个 conv/linear 层的 gW/gb 缓冲区中累积梯度。
    // 每个 mini-batch 调用一次 adam_step() 或 sgd_step()。
    void backward_sample() {
        Tensor g = sce.backward();                  // (1,1,10)
        Tensor g_flat = fc.backward(g);              // 288-vector, flat layout

        Tensor gi(32, 3, 3);
        gi.data = g_flat.data;
        gi = p3.backward(gi);
        gi = r3.backward(gi);
        gi = c3.backward(gi);
        gi = p2.backward(gi);
        gi = r2.backward(gi);
        gi = c2.backward(gi);
        gi = p1.backward(gi);
        gi = r1.backward(gi);
        (void)c1.backward(gi);
    }
};

} // namespace cnn

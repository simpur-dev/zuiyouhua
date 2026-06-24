#pragma once
// layers.h - CNN 各层前向传播与反向传播的纯 C++ 实现，不依赖任何外部框架。
//
// 所有层遵循同一模式：
//   forward(x)              - 前向传播，同时保存反向所需的中间结果
//   backward(grad_out)     - 反向传播，返回上游梯度；有权重层同时累积 gW、gb
//   params()               - 返回可学习参数列表
//
// 包含的层：
//   Conv2D            2D 卷积（stride=1，padding 可配），有权重 W 和偏置 b
//   ReLU              激活函数 f(x)=max(0,x)
//   MaxPool2x2        2x2 最大池化（stride=2）
//   Flatten           (C,H,W) -> 展平向量
//   Linear            全连接 y = W·x + b，Xavier 初始化
//   SoftmaxCrossEntropy  softmax + 交叉熵融合实现（数值稳定）

#include "tensor.h"
#include <vector>
#include <utility>
#include <random>
#include <cmath>
#include <algorithm>

namespace cnn {

using Param = std::pair<std::vector<float>*, std::vector<float>*>;

struct Layer {
    virtual ~Layer() = default;
    virtual Tensor forward(const Tensor& x) = 0;
    virtual Tensor backward(const Tensor& grad_out) = 0;
    virtual std::vector<Param> params() { return {}; }
    virtual const char* name() const = 0;
    virtual void zero_grad() {}      // 默认：无梯度可清零
};

// ----------------- Conv2D (stride=1, padding configurable) -----------------
class Conv2D : public Layer {
public:
    int in_c, out_c, kh, kw, pad;
    std::vector<float> W;  // [out_c, in_c, kh, kw]
    std::vector<float> b;  // [out_c]
    std::vector<float> gW, gb;

    // X：反向传播时需要用到前向输入，因此缓存一份完整输入张量。
    Tensor X;

    Conv2D(int in_c, int out_c, int k, int pad, std::mt19937& rng)
        : in_c(in_c), out_c(out_c), kh(k), kw(k), pad(pad),
          W((std::size_t)out_c * in_c * k * k), b((std::size_t)out_c, 0.f),
          gW((std::size_t)out_c * in_c * k * k, 0.f), gb((std::size_t)out_c, 0.f) {
        he_init_2d(W, in_c * k * k, rng);
    }

    const char* name() const override { return "Conv2D"; }

    std::vector<Param> params() override { return {{&W, &gW}, {&b, &gb}}; }

    void zero_grad() override {
        std::fill(gW.begin(), gW.end(), 0.f);
        std::fill(gb.begin(), gb.end(), 0.f);
    }

    // 前向传播：卷积操作
    // 输入 x: (in_c, H, W)，输出 y: (out_c, H', W')
    // H' = H + 2*pad - kh + 1, W' = W + 2*pad - kw + 1
    Tensor forward(const Tensor& x) override {
        X = x;
        const int H  = x.H + 2 * pad - kh + 1;
        const int Wd = x.W + 2 * pad - kw + 1;
        Tensor y(out_c, H, Wd);

        // 遍历所有输出通道（每张输出特征图对应一个卷积核）
        for (int oc = 0; oc < out_c; ++oc) {
            // 遍历输出特征图上的每一个空间位置 (oy, ox)
            for (int oy = 0; oy < H; ++oy) {
                for (int ox = 0; ox < Wd; ++ox) {
                    // 初始化为偏置，累加所有输入通道和卷积核权重的点积
                    float s = b[(std::size_t)oc];
                    // 遍历输入通道
                    for (int ic = 0; ic < in_c; ++ic) {
                        // 遍历卷积核的高度 ky 和宽度 kx
                        for (int ky = 0; ky < kh; ++ky) {
                            // 将输出坐标映射回输入坐标（含 padding 处理）
                            const int iy = oy + ky - pad;
                            if (iy < 0 || iy >= x.H) continue;
                            for (int kx = 0; kx < kw; ++kx) {
                                const int ix = ox + kx - pad;
                                if (ix < 0 || ix >= x.W) continue;
                                // 取出权重 W[oc, ic, ky, kx] 与输入像素 x[ic, iy, ix] 做点积累加
                                s += W[(((std::size_t)oc * in_c + ic) * kh + ky) * kw + kx]
                                  * x.at(ic, iy, ix);
                            }
                        }
                    }
                    // 写入输出特征图 (oc, oy, ox) 位置
                    y.at(oc, oy, ox) = s;
                }
            }
        }
        return y;
    }

    // 反向传播：计算输入梯度、权重梯度、偏置梯度
    // grad_out: (out_c, H', W') 来自下一层
    // 返回 grad_in: (in_c, H, W) 传给上一层
    Tensor backward(const Tensor& grad_out) override {
        Tensor grad_in(in_c, X.H, X.W);
        grad_in.zero();
        const int H = grad_out.H, Wd = grad_out.W;

        // 遍历每个输出通道、每个空间位置
        for (int oc = 0; oc < out_c; ++oc) {
            for (int oy = 0; oy < H; ++oy) {
                for (int ox = 0; ox < Wd; ++ox) {
                    const float go = grad_out.at(oc, oy, ox);
                    // 偏置梯度：gb[oc] += grad_out 在该通道所有位置之和（这里简化为直接累加）
                    gb[(std::size_t)oc] += go;
                    // 对输入通道和卷积核逐元素反向传播
                    for (int ic = 0; ic < in_c; ++ic) {
                        for (int ky = 0; ky < kh; ++ky) {
                            const int iy = oy + ky - pad;
                            if (iy < 0 || iy >= X.H) continue;
                            for (int kx = 0; kx < kw; ++kx) {
                                const int ix = ox + kx - pad;
                                if (ix < 0 || ix >= X.W) continue;
                                const std::size_t widx =
                                    (((std::size_t)oc * in_c + ic) * kh + ky) * kw + kx;
                                // 权重梯度：gW += grad_out * 输入像素（链式法则 dL/dW = dL/dy * x）
                                gW[widx] += go * X.at(ic, iy, ix);
                                // 输入梯度：grad_in += grad_out * 权重（链式法则 dL/dx = dL/dy * W）
                                grad_in.at(ic, iy, ix) += go * W[widx];
                            }
                        }
                    }
                }
            }
        }
        return grad_in;
    }
};

// ----------------- ReLU -----------------
// ReLU(x) = max(0, x)，为网络引入非线性
// 前向：x>0 保持原值，x<=0 置为 0
// 反向：梯度乘以 mask（x>0 处为1，x<=0 处为0）
class ReLU : public Layer {
public:
    Tensor mask;  // 前向传播时记录每个位置是否大于0，供反向传播使用
    const char* name() const override { return "ReLU"; }
    Tensor forward(const Tensor& x) override {
        Tensor y(x.C, x.H, x.W);
        mask = Tensor(x.C, x.H, x.W);
        for (std::size_t i = 0; i < x.data.size(); ++i) {
            float v = x.data[i];
            mask.data[i] = v > 0.f ? 1.f : 0.f;  // 记录激活状态
            y.data[i] = v > 0.f ? v : 0.f;        // max(0, x)
        }
        return y;
    }
    Tensor backward(const Tensor& g) override {
        // dL/dx = dL/dy * mask，将梯度仅回传给被激活的位置
        Tensor r(g.C, g.H, g.W);
        for (std::size_t i = 0; i < g.data.size(); ++i) r.data[i] = g.data[i] * mask.data[i];
        return r;
    }
};

// ----------------- MaxPool 2x2, stride 2 -----------------
// 最大池化：将输入划分成 2x2 窗口，每个窗口取最大值输出，尺寸减半
// 无可学习参数，前向传播需记录最大值位置（argmax）供反向传播使用
class MaxPool2x2 : public Layer {
public:
    Tensor X;
    std::vector<int> argmax;  // 记录每个 2x2 窗口中最大值在输入中的扁平索引
    int outH, outW;

    const char* name() const override { return "MaxPool2x2"; }

    // 前向传播：遍历每个通道、每个输出位置，找出 2x2 窗口中的最大值
    Tensor forward(const Tensor& x) override {
        X = x;
        outH = x.H / 2;
        outW = x.W / 2;
        Tensor y(x.C, outH, outW);
        argmax.assign((std::size_t)x.C * outH * outW, 0);
        for (int c = 0; c < x.C; ++c) {
            for (int oy = 0; oy < outH; ++oy) {
                for (int ox = 0; ox < outW; ++ox) {
                    float best = -1e30f;
                    int   bi = 0, bj = 0;
                    // 在 2x2 窗口内遍历，找到最大值及其位置
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            int iy = oy * 2 + dy;
                            int ix = ox * 2 + dx;
                            float v = x.at(c, iy, ix);
                            if (v > best) { best = v; bi = iy; bj = ix; }
                        }
                    }
                    y.at(c, oy, ox) = best;
                    // 保存最大值在输入中的扁平索引，供反向传播定位
                    argmax[((std::size_t)c * outH + oy) * outW + ox] = bi * x.W + bj;
                }
            }
        }
        return y;
    }

    // 反向传播：梯度仅回传给前向传播时取得最大值的那个位置
    Tensor backward(const Tensor& g) override {
        Tensor gi(X.C, X.H, X.W);
        gi.zero();
        for (int c = 0; c < X.C; ++c) {
            for (int oy = 0; oy < outH; ++oy) {
                for (int ox = 0; ox < outW; ++ox) {
                    // 从 argmax 中恢复最大值在前向输入中的位置
                    int li = argmax[((std::size_t)c * outH + oy) * outW + ox];
                    int iy = li / X.W;
                    int ix = li % X.W;
                    // 梯度只写入最大值位置，其他位置保持0
                    gi.data[((std::size_t)c * X.H + iy) * X.W + ix] += g.at(c, oy, ox);
                }
            }
        }
        return gi;
    }
};

// ----------------- Flatten（展平层）-----------------
// 将输入 (C,H,W) 保持数据不变地透传，在反向传播时原样返回梯度。
// 主要用于将卷积层输出的多通道特征图摊平为一维向量，送入全连接层。
class Flatten : public Layer {
public:
    int C, H, W;
    const char* name() const override { return "Flatten"; }
    Tensor forward(const Tensor& x) override {
        C = x.C; H = x.H; W = x.W;
        return x;  // data layout is already flat (C*H*W)
    }
    Tensor backward(const Tensor& g) override { return g; }  // 反向直接原样返回，供调用方重新 reshape 为 (C,H,W)
};

// ----------------- Linear (Fully Connected) -----------------
// 全连接层：y = W·x + b，W 形状 (out_dim, in_dim)，b 形状 (out_dim,)
// 输入 x: (1, 1, in_dim)，输出 y: (1, 1, out_dim)
class Linear : public Layer {
public:
    int in_dim, out_dim;
    std::vector<float> W;  // 权重矩阵 [out_dim, in_dim]
    std::vector<float> b;   // 偏置向量 [out_dim]
    std::vector<float> gW, gb;  // 对应梯度
    Tensor X;  // 缓存输入，供反向传播计算权重梯度使用

    Linear(int in_d, int out_d, std::mt19937& rng)
        : in_dim(in_d), out_dim(out_d),
          W((std::size_t)out_d * in_d), b((std::size_t)out_d, 0.f),
          gW((std::size_t)out_d * in_d, 0.f), gb((std::size_t)out_d, 0.f) {
        glorot_init(W, in_d, out_d, rng);  // Xavier 初始化
    }
    const char* name() const override { return "Linear"; }
    std::vector<Param> params() override { return {{&W, &gW}, {&b, &gb}}; }
    void zero_grad() override {
        std::fill(gW.begin(), gW.end(), 0.f);
        std::fill(gb.begin(), gb.end(), 0.f);
    }

    // 前向：y[o] = Σ_i (W[o,i] * x[i]) + b[o]
    Tensor forward(const Tensor& x) override {
        X = x;
        Tensor y(1, 1, out_dim);
        for (int o = 0; o < out_dim; ++o) {
            float s = b[(std::size_t)o];
            for (int i = 0; i < in_dim; ++i) s += W[(std::size_t)o * in_dim + i] * x.data[(std::size_t)i];
            y.data[(std::size_t)o] = s;
        }
        return y;
    }

    // 反向传播（链式法则）：
    //   dL/dX  = dL/dy · W^T  （回传给上一层的梯度）
    //   dL/dW  = dL/dy · x^T  （累积到 gW）
    //   dL/db  = dL/dy        （累积到 gb）
    Tensor backward(const Tensor& g) override {
        Tensor gx(1, 1, in_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float go = g.data[(std::size_t)o];
            gb[(std::size_t)o] += go;  // 偏置梯度
            for (int i = 0; i < in_dim; ++i) {
                gW[(std::size_t)o * in_dim + i] += go * X.data[(std::size_t)i];  // 权重梯度
                gx.data[(std::size_t)i] += go * W[(std::size_t)o * in_dim + i];  // 输入梯度
            }
        }
        return gx;
    }
};

// ----------------- Softmax + 交叉熵损失（融合实现）-----------------
// 前向：对 logits 做 softmax 归一化，返回概率分布并缓存。
// 反向：dL/dlogits = (softmax - y_onehot) / N（调用方再做 batch 平均）。
class SoftmaxCrossEntropy : public Layer {
public:
    Tensor probs;  // (1,1,10)
    int label;
    const char* name() const override { return "SoftmaxCrossEntropy"; }

    Tensor forward(const Tensor& logits) override {
        // logits 形状 (1,1,10)；标签通过 loss() 方法在 forward 之后设置。
        const int n = (int)logits.data.size();
        float m = -1e30f;
        for (float v : logits.data) if (v > m) m = v;
        float sum = 0.f;
        std::vector<float> expv((std::size_t)n);
        for (int i = 0; i < n; ++i) {
            expv[(std::size_t)i] = std::exp(logits.data[(std::size_t)i] - m);
            sum += expv[(std::size_t)i];
        }
        probs = Tensor(1, 1, n);
        const float inv_sum = 1.f / sum;
        for (int i = 0; i < n; ++i) probs.data[(std::size_t)i] = expv[(std::size_t)i] * inv_sum;
        return probs;
    }

    float loss(int lab) {
        label = lab;
        const float p = probs.data[(std::size_t)label] < 1e-12f ? 1e-12f : probs.data[(std::size_t)label];
        return -std::log(p);
    }

    Tensor backward(const Tensor& /*grad_unused*/) override { return backward(); }
    Tensor backward() {
        // 每样本梯度 dL/dlogits = (softmax - onehot)。调用方会除以 batch_size，
        // 得到 mini-batch SGD 所需的平均损失梯度（见 CnnNet::backward_sample）。
        Tensor g(1, 1, (int)probs.data.size());
        for (std::size_t i = 0; i < probs.data.size(); ++i)
            g.data[i] = probs.data[i];
        g.data[(std::size_t)label] -= 1.f;
        return g;
    }
};

} // namespace cnn

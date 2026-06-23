#pragma once
// 简单的 N 维张量库，专为手写 CNN 设计。
// 存储方式：按通道优先的 row-major 顺序 (C×H×W) 连续存放为单条 float 缓冲。

#include <cstddef>
#include <vector>
#include <cassert>
#include <cstring>
#include <random>
#include <cmath>
#include <algorithm>
#include <iostream>

namespace cnn {

struct Tensor {
    int C = 0, H = 0, W = 0;
    std::vector<float> data;

    Tensor() = default;
    Tensor(int c, int h, int w) : C(c), H(h), W(w), data((std::size_t)c * h * w, 0.f) {}
    Tensor(int c, int h, int w, float v) : C(c), H(h), W(w), data((std::size_t)c * h * w, v) {}

    std::size_t size() const { return data.size(); }

    float&       at(int c, int h, int w)       { return data[((std::size_t)c * H + h) * W + w]; }
    const float& at(int c, int h, int w) const { return data[((std::size_t)c * H + h) * W + w]; }

    // 张量结构：(C, H, W) 三元组标记形状，data 按 C×H×W 扁平连续存放。
// 索引约定：at(c,h,w) -> data[c*H*W + h*W + w]，其中 W 为宽度方向步长。
struct Tensor {
    int C = 0, H = 0, W = 0;
    std::vector<float> data;  // 连续 float 缓冲，大小恒等于 C*H*W

    Tensor() = default;
    // 按指定形状构造张量，默认用 0.0 填充；第三个参数可指定统一初始值。
    Tensor(int c, int h, int w) : C(c), H(h), W(w), data((std::size_t)c * h * w, 0.f) {}
    Tensor(int c, int h, int w, float v) : C(c), H(h), W(w), data((std::size_t)c * h * w, v) {}

    std::size_t size() const { return data.size(); }

    // 三维索引访问，越界时由调用方保证合法。
    float&       at(int c, int h, int w)       { return data[((std::size_t)c * H + h) * W + w]; }
    const float& at(int c, int h, int w) const { return data[((std::size_t)c * H + h) * W + w]; }

    // 将 (c,h,w) 三维索引折算为 data 中的线性下标。
    inline std::size_t idx(int c, int h, int w) const { return ((std::size_t)c * H + h) * W + w; }

    void zero() { std::fill(data.begin(), data.end(), 0.f); }
    void fill(float v) { std::fill(data.begin(), data.end(), v); }
};

// He 初始化（Kaiming Init），专为 ReLU 系列网络设计。
// 对权重做均值为 0、标准差为 sqrt(2/fan_in) 的正态分布采样，
// 其中 fan_in 为该层输入通道数 × 卷积核尺寸。
inline void he_init_2d(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(2.0f / fan_in);
    std::normal_distribution<float> dist(0.f, s);
    for (auto& v : w) v = dist(rng);
}

// Xavier 初始化（Glrot），适用于含 Sigmoid/tanh 的全连接层。
// 对权重做均匀分布采样，范围为 [-s, s]，s = sqrt(6/(fan_in + fan_out))。
inline void glorot_init(std::vector<float>& w, int fan_in, int fan_out, std::mt19937& rng) {
    float s = std::sqrt(6.0f / (fan_in + fan_out));
    std::uniform_real_distribution<float> dist(-s, s);
    for (auto& v : w) v = dist(rng);
}

} // namespace cnn

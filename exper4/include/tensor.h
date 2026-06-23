#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <random>
#include <iostream>
#include <cassert>

namespace bp {

// ---------------------------------------------------------------------------
// Tensor: 2D 张量（行主序存储）
//
// 行主序: data[r*cols + c] 访问第 r 行第 c 列
// 支持下标访问 data[i] 按行展平后的第 i 个元素
// ---------------------------------------------------------------------------
struct Tensor {
    int rows = 0, cols = 0;
    std::vector<float> data;

    Tensor() = default;
    Tensor(int r, int c, float fill = 0.f) : rows(r), cols(c), data((std::size_t)r * c, fill) {}

    int size() const { return rows * cols; }

    float&       at(int r, int c)       { return data[(std::size_t)r * cols + c]; }
    const float& at(int r, int c) const { return data[(std::size_t)r * cols + c]; }

    void zero() { std::fill(data.begin(), data.end(), 0.f); }
    void fill(float v) { std::fill(data.begin(), data.end(), v); }

    // 展平索引（行主序）
    float&       operator[](int i)       { return data[(std::size_t)i]; }
    const float& operator[](int i) const { return data[(std::size_t)i]; }
};

// ---------------------------------------------------------------------------
// 权重初始化函数
//
// 初始化方式的选择原则:
//   ReLU / LeakyReLU -> He 初始化
//   tanh / sigmoid   -> LeCun 初始化
//
// fan_in: 当前层输入维数（神经元数量）
// 公式推导参考:
//   He et al. "Delving Deep into Rectifiers" (2015)
//   LeCun et al. "Efficient BackProp" (1998)
// ---------------------------------------------------------------------------

// He 初始化: 适用于 ReLU 系列激活函数
//   权重服从 N(0, sqrt(2/fan_in))
inline void he_init(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(2.0f / fan_in);
    std::normal_distribution<float> dist(0.f, s);
    for (auto& v : w) v = dist(rng);
}

// LeCun 均匀初始化: 适用于 tanh / sigmoid 等有界激活函数
//   权重在 [-sqrt(3/fan_in), sqrt(3/fan_in)] 均匀分布
//   两种初始化方差相同（正态/均匀等价）
inline void lecun_init(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(3.0f / fan_in);
    std::uniform_real_distribution<float> dist(-s, s);
    for (auto& v : w) v = dist(rng);
}

// LeCun 小范围初始化: 用于超大规模层（避免第一次前向传播梯度爆炸）
//   方差缩小为标准 LeCun 的一半（1.5/fan_in），即均匀区间减半
inline void lecun_init_small(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(1.5f / fan_in);   // 用 1.5 代替 3.0，方差减半
    std::uniform_real_distribution<float> dist(-s, s);
    for (auto& v : w) v = dist(rng);
}

} // namespace bp

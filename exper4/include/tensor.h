#pragma once
// tensor.h - 手写 BP 神经网络所需的 2D 张量库与权重初始化函数。
//
// 本文件提供：
//   Tensor        - 行主序（row-major）2D 浮点张量，带下标访问和填充操作
//   he_init       - He（Kaiming）初始化，适合 ReLU 系列激活函数
//   lecun_init    - LeCun 均匀初始化，适合 tanh / sigmoid 等有界激活函数
//   lecun_init_small - LeCun 小范围初始化，用于超大规模层防止梯度爆炸
//
// 依赖：无外部库，纯 C++ 标准实现。

#include <vector>
#include <cmath>
#include <algorithm>
#include <random>
#include <iostream>
#include <cassert>

namespace bp {

// ---------------------------------------------------------------------------
// Tensor: 2D 浮点张量，行主序（row-major）存储
//
// 内存布局：data[r*cols + c] 即第 r 行第 c 列元素。
// 支持两种访问方式：
//   at(r,c)   - 二维索引访问（带边界语义）
//   data[i]   - 扁平一维访问（i = r*cols + c）
// ---------------------------------------------------------------------------
struct Tensor {
    int rows = 0, cols = 0;
    std::vector<float> data;  // 连续 float 缓冲区，大小恒等于 rows*cols

    Tensor() = default;
    // 按指定形状构造张量，默认用 fill_value 填充
    Tensor(int r, int c, float fill_value = 0.f) : rows(r), cols(c), data((std::size_t)r * c, fill_value) {}

    // 返回张量元素总数
    int size() const { return rows * cols; }

    // 二维下标访问，越界行为未定义（调用方保证合法性）
    float&       at(int r, int c)       { return data[(std::size_t)r * cols + c]; }
    const float& at(int r, int c) const { return data[(std::size_t)r * cols + c]; }

    // 将所有元素置零
    void zero() { std::fill(data.begin(), data.end(), 0.f); }
    // 将所有元素填充为指定值
    void fill(float v) { std::fill(data.begin(), data.end(), v); }

    // 一维扁平访问（等价于 data[r*cols + c]）
    float&       operator[](int i)       { return data[(std::size_t)i]; }
    const float& operator[](int i) const { return data[(std::size_t)i]; }
};

// ---------------------------------------------------------------------------
// 权重初始化函数
//
// 选择原则：
//   ReLU / LeakyReLU 等非饱和激活函数 -> He 初始化
//   tanh / sigmoid 等饱和激活函数     -> LeCun 初始化
//
// fan_in: 当前层输入维数（即当前层神经元数量）
//
// 理论参考：
//   He et al.  "Delving Deep into Rectifiers" (2015)    -> He 初始化
//   LeCun et al. "Efficient BackProp" (1998)            -> LeCun 初始化
// ---------------------------------------------------------------------------

// He（Kaiming）初始化：专为 ReLU 系列网络设计
// 权重服从均值为 0、标准差为 sqrt(2/fan_in) 的正态分布。
// 原理：ReLU 会将一半负值截断为零，方差需补偿为原来的两倍。
inline void he_init(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(2.0f / fan_in);
    std::normal_distribution<float> dist(0.f, s);
    for (auto& v : w) v = dist(rng);
}

// LeCun 均匀初始化：适用于 tanh / sigmoid 等有界激活函数
// 权重在 [-sqrt(3/fan_in), sqrt(3/fan_in)] 区间均匀分布，
// 正态版与均匀版的方差相同（此处采用均匀分布，数值更稳定）。
inline void lecun_init(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(3.0f / fan_in);
    std::uniform_real_distribution<float> dist(-s, s);
    for (auto& v : w) v = dist(rng);
}

// LeCun 小范围初始化：用于超大规模层（fan_in 极大时）
// 相比标准 LeCun，将方差减半（1.5/fan_in），防止第一次前向传播时输出过大。
inline void lecun_init_small(std::vector<float>& w, int fan_in, std::mt19937& rng) {
    float s = std::sqrt(1.5f / fan_in);  // 用 1.5 代替 3.0，方差减半
    std::uniform_real_distribution<float> dist(-s, s);
    for (auto& v : w) v = dist(rng);
}

} // namespace bp

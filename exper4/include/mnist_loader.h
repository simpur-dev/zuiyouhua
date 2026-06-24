#pragma once
// mnist_loader.h - MNIST 数据集加载器，将 IDX 格式文件解析为内存中的图像和标签向量。
//
// MNIST 数据集官网：http://yann.lecun.com/exdb/mnist/
// 官方格式为 IDX（又称 idx）格式：大端序（big-endian），无填充，
// 图像像素值为 0..255 uint8，标签值为 0..9 uint8。
//
// 本文件提供：
//   MnistData       - 图像（784维向量）与标签的容器结构
//   be32            - 大端序 32 位无符号整数读取（IDX 格式约定）
//   load_idx_images - 加载 IDX3-ubyte 图像文件
//   load_idx_labels - 加载 IDX1-ubyte 标签文件
//
// 数据归一化：加载图像时自动将 uint8 像素 [0,255] 转换为 float [0.0, 1.0]。

#include "tensor.h"
#include <string>
#include <vector>
#include <fstream>
#include <cstdint>

namespace bp {

// ---------------------------------------------------------------------------
// MnistData: MNIST 数据集容器
//
// images 中每个向量长度为 784（28×28 像素展平），
// 标签 labels 中每个元素为整数 0..9，与 images 一一对应。
// ---------------------------------------------------------------------------
struct MnistData {
    // 每个元素的 data 为一行 784 维 float 向量，像素值归一化到 [0,1]
    std::vector<std::vector<float>> images;
    // 每个元素为 0..9 的类别标签
    std::vector<int>               labels;
};

// ---------------------------------------------------------------------------
// 字节序转换（IDX 格式为网络字节序，即大端序）
// ---------------------------------------------------------------------------

// 从大端字节序读取 32 位无符号整数（BSB → host-endian）。
// IDX 格式规定所有多字节整数均采用大端存储，因此读取时必须做字节序转换。
inline uint32_t be32(const uint8_t* p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
           (uint32_t)p[2] << 8  |  (uint32_t)p[3];
}

// ---------------------------------------------------------------------------
// 加载 IDX3-ubyte 图像文件（train-images-idx3-ubyte / t10k-images-idx3-ubyte）
//
// 文件头部（大端序，共 16 字节）：
//   [magic(4B)] [item_count(4B)] [rows(4B)] [cols(4B)] [pixel data...]
//   magic = 2051
//
// 参数：
//   path   - 文件路径（相对于 data_dir）
//   out    - 输出容器（images 将 append 新数据）
//   limit  - 最大加载样本数，-1 表示加载全部
// 返回值：成功返回 true，失败返回 false（文件不存在或格式错误）
// ---------------------------------------------------------------------------
inline bool load_idx_images(const std::string& path, MnistData& out, int limit = -1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "open failed: " << path << "\n"; return false; }

    // 读取并解析 16 字节文件头
    uint8_t h[16];
    f.read((char*)h, 16);
    if (f.gcount() != 16) { std::cerr << "short header: " << path << "\n"; return false; }

    uint32_t magic = be32(h), n = be32(h + 4), rows = be32(h + 8), cols = be32(h + 12);
    if (magic != 2051) { std::cerr << "bad image magic: " << magic << "\n"; return false; }
    if (limit > 0) n = (uint32_t)std::min<int>((int)n, limit);

    // 为新数据预留空间，避免频繁 realloc
    out.images.reserve(out.images.size() + n);
    std::vector<uint8_t> buf(rows * cols);

    // 逐样本读取：uint8 像素 -> float 归一化 -> push_back
    for (uint32_t i = 0; i < n; ++i) {
        f.read((char*)buf.data(), rows * cols);
        if (f.gcount() != (std::streamsize)(rows * cols)) {
            std::cerr << "short read at sample " << i << "\n"; return false;
        }
        std::vector<float> flat(rows * cols);
        for (std::size_t p = 0; p < flat.size(); ++p) flat[p] = buf[p] / 255.f;
        out.images.push_back(std::move(flat));
    }
    return true;
}

// ---------------------------------------------------------------------------
// 加载 IDX1-ubyte 标签文件（train-labels-idx1-ubyte / t10k-labels-idx1-ubyte）
//
// 文件头部（大端序，共 8 字节）：
//   [magic(4B)] [item_count(4B)] [labels...]
//   magic = 2049
//
// 参数：
//   path   - 文件路径（相对于 data_dir）
//   out    - 输出容器（labels 将 append 新数据）
//   limit  - 最大加载样本数，-1 表示加载全部
// 返回值：成功返回 true，失败返回 false
// ---------------------------------------------------------------------------
inline bool load_idx_labels(const std::string& path, MnistData& out, int limit = -1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "open failed: " << path << "\n"; return false; }

    // 读取并解析 8 字节文件头
    uint8_t h[8];
    f.read((char*)h, 8);
    if (f.gcount() != 8) { std::cerr << "short header: " << path << "\n"; return false; }

    uint32_t magic = be32(h), n = be32(h + 4);
    if (magic != 2049) { std::cerr << "bad label magic: " << magic << "\n"; return false; }
    if (limit > 0) n = (uint32_t)std::min<int>((int)n, limit);

    // 批量读取标签数据，效率更高
    out.labels.reserve(out.labels.size() + n);
    std::vector<uint8_t> buf(n);
    f.read((char*)buf.data(), n);
    if ((uint32_t)f.gcount() != n) { std::cerr << "short label read\n"; return false; }
    for (uint32_t i = 0; i < n; ++i) out.labels.push_back((int)buf[i]);
    return true;
}

} // namespace bp

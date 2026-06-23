#pragma once

#include "tensor.h"
#include <string>
#include <vector>
#include <fstream>
#include <cstdint>

namespace bp {

// ---------------------------------------------------------------------------
// MnistData: MNIST 数据集容器
//
// images: 图像数据，每个图像为 784 维向量（28×28 像素归一化到 [0,1]）
// labels: 标签，每个为整数 0..9
// ---------------------------------------------------------------------------
struct MnistData {
    std::vector<std::vector<float>> images;  // 每个图像: 784 个 float (28×28, /255)
    std::vector<int>               labels;   // 每个标签: 0..9
};

// ---------------------------------------------------------------------------
// 字节序转换（IDX 格式为大端序）
// ---------------------------------------------------------------------------

// 从大端字节序读取 32 位无符号整数
// IDX 格式（MNIST 官方）规定所有多字节整数均采用大端存储
inline uint32_t be32(const uint8_t* p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
           (uint32_t)p[2] << 8  |  (uint32_t)p[3];
}

// ---------------------------------------------------------------------------
// 加载 IDX3-ubyte 格式图像文件（MNIST train/test 图像）
//
// 文件格式: 大端序
//   [magic number(32b)] [item count(32b)] [rows(32b)] [cols(32b)] [pixels...]
//   magic = 2051
//
// 参数:
//   path: 文件路径
//   out: 输出容器（images 将 append 新数据）
//   limit: 最大加载样本数，-1 表示全部
// 返回值: 成功返回 true，失败返回 false
// ---------------------------------------------------------------------------
inline bool load_idx_images(const std::string& path, MnistData& out, int limit = -1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "open failed: " << path << "\n"; return false; }
    uint8_t h[16];
    f.read((char*)h, 16);
    if (f.gcount() != 16) { std::cerr << "short header: " << path << "\n"; return false; }
    uint32_t magic = be32(h), n = be32(h + 4), rows = be32(h + 8), cols = be32(h + 12);
    if (magic != 2051) { std::cerr << "bad image magic: " << magic << "\n"; return false; }
    if (limit > 0) n = (uint32_t)std::min<int>((int)n, limit);
    out.images.reserve(out.images.size() + n);
    std::vector<uint8_t> buf(rows * cols);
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
// 加载 IDX1-ubyte 格式标签文件（MNIST train/test 标签）
//
// 文件格式: 大端序
//   [magic number(32b)] [item count(32b)] [labels...]
//   magic = 2049
//
// 参数:
//   path: 文件路径
//   out: 输出容器（labels 将 append 新数据）
//   limit: 最大加载样本数，-1 表示全部
// 返回值: 成功返回 true，失败返回 false
// ---------------------------------------------------------------------------
inline bool load_idx_labels(const std::string& path, MnistData& out, int limit = -1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "open failed: " << path << "\n"; return false; }
    uint8_t h[8];
    f.read((char*)h, 8);
    if (f.gcount() != 8) { std::cerr << "short header: " << path << "\n"; return false; }
    uint32_t magic = be32(h), n = be32(h + 4);
    if (magic != 2049) { std::cerr << "bad label magic: " << magic << "\n"; return false; }
    if (limit > 0) n = (uint32_t)std::min<int>((int)n, limit);
    out.labels.reserve(out.labels.size() + n);
    std::vector<uint8_t> buf(n);
    f.read((char*)buf.data(), n);
    if ((uint32_t)f.gcount() != n) { std::cerr << "short label read\n"; return false; }
    for (uint32_t i = 0; i < n; ++i) out.labels.push_back((int)buf[i]);
    return true;
}

} // namespace bp

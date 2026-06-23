#pragma once
// MNIST IDX 格式数据加载器，读取四个文件：
//   train-images-idx3-ubyte.ubyte   (60000 × 28 × 28，灰度字节)
//   train-labels-idx1-ubyte.ubyte   (60000 标签，0~9)
//   t10k-images-idx3-ubyte.ubyte    (10000 × 28 × 28，测试集图片)
//   t10k-labels-idx1-ubyte.ubyte    (10000 标签，测试集标签)
// 返回值：将每张图片转为 float Tensor，形状 (1,28,28)，像素值归一化到 [0,1]。

#include "tensor.h"
#include <string>
#include <vector>
#include <fstream>
#include <cstdint>

namespace cnn {

// MNIST 数据集容器：images 为 Tensor 向量（每张形状 (1,28,28)，像素值 [0,1]），
// labels 为对应标签向量（每元素 0~9）。
struct MnistData {
    std::vector<Tensor> images;
    std::vector<int>    labels;
};

// 读取大端 32 位无符号整数（MNIST 文件采用大端存储）。
inline uint32_t be32(const uint8_t* p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
           (uint32_t)p[2] << 8  |  (uint32_t)p[3];
}

// 从指定路径加载 MNIST 图片文件（IDX3 格式）。
// limit > 0 时最多读取 limit 张图片；默认 limit=-1 表示全部读取。
// 读取后将每个像素字节除以 255.0f，转换为 [0,1] 范围的 float 并存入 out。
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
        Tensor t(1, (int)rows, (int)cols);
        for (int p = 0; p < (int)rows * (int)cols; ++p) t.data[p] = buf[p] / 255.f;
        out.images.push_back(std::move(t));
    }
    return true;
}

// 从指定路径加载 MNIST 标签文件（IDX1 格式）。
// limit > 0 时最多读取 limit 个标签；默认 limit=-1 表示全部读取。
// 将每个标签字节转为 int（范围 0~9）并存入 out。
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

} // namespace cnn

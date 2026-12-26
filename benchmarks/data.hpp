#pragma once

#include "kernel.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int folds = 5;
constexpr int cache_mb = 64;
constexpr size_t mib = 1ull << 20;
static_assert(sizeof(size_t) == 8);

inline size_t available_ram() {
#ifdef _WIN32
    MEMORYSTATUSEX info{};
    info.dwLength = sizeof(info);
    if (GlobalMemoryStatusEx(&info)) return info.ullAvailPhys;
#else
    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    size_t kb;
    while (mem >> key >> kb >> unit)
        if (key == "MemAvailable:") return kb * 1024;
#endif
    throw std::runtime_error("cannot determine available RAM");
}

struct Budget {
    size_t bytes = 0;
    void add(size_t count, size_t width) {
        if (count > (SIZE_MAX - bytes) / width)
            throw std::overflow_error("memory estimate overflow");
        bytes += count * width;
    }
};

// data.svm and data.folds have matching rows. Fold -1 is reserved for
// one independent reference prediction pass and never enters a kernel.
struct Data {
    Shape s{};
    std::vector<double> labels, x;
    std::vector<int> fold, source;
    std::vector<std::vector<svm_node>> raw;
    std::vector<svm_node*> rows;

    void read(const std::string& base, bool reference, bool gpu) {
        std::ifstream input(base + ".svm"), indices(base + ".folds");
        if (!input || !indices) throw std::runtime_error("missing .svm or .folds input");
        std::string line;
        std::map<int, std::vector<int>> counts;
        int previous = -1;
        size_t nonzeros = 0;
        for (int pass = 0; pass < 2; ++pass) {
            size_t row = 0;
            int train = 0;
            while (std::getline(input, line)) {
                if (line.size() > INT_MAX || row >= INT_MAX - 2)
                    throw std::runtime_error("input too large");
                char* p = line.data();
                char* end;
                double label = std::strtod(p, &end);
                if (p == end || (*end && *end != ' ' && *end != '\t' && *end != '\r') ||
                    !(label >= INT_MIN && label <= INT_MAX) || label != std::trunc(label))
                    throw std::runtime_error("invalid class label");
                p = end;
                if (!pass) {
                    int id, f;
                    if (!(indices >> id >> f) || id <= previous || f < -1 || f >= folds)
                        throw std::runtime_error("invalid row ID or fold assignment");
                    previous = id;
                    source.push_back(id);
                    labels.push_back(label);
                    fold.push_back(f);
                    if (f >= 0) {
                        ++s.n;
                        ++counts.try_emplace(int(label), folds, 0).first->second[f];
                    }
                } else if (row >= labels.size() || labels[row] != label) {
                    throw std::runtime_error("input changed during read");
                }
                int last = 0;
                for (;;) {
                    while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
                    if (!*p) break;
                    long col = std::strtol(p, &end, 10);
                    if (col <= last || col >= INT_MAX || *end != ':')
                        throw std::runtime_error("expected increasing positive feature indices");
                    last = int(col);
                    p = end + 1;
                    double v = std::strtod(p, &end);
                    if (p == end || !std::isfinite(v) || (*end && *end != ' ' && *end != '\t' && *end != '\r'))
                        throw std::runtime_error("invalid feature value");
                    p = end;
                    if (!pass) {
                        ++nonzeros;
                        if (fold[row] >= 0) s.d = std::max(s.d, last);
                    } else if (reference) {
                        raw[row].push_back({last, v});
                    } else if (fold[row] >= 0) {
                        if (last > s.d) throw std::runtime_error("input changed during read");
                        x[size_t(train) * s.d + last - 1] = v;
                    }
                }
                if (pass && reference) {
                    raw[row].push_back({-1, 0.});
                    rows.push_back(raw[row].data());
                }
                if (fold[row++] >= 0) ++train;
            }
            if (!input.eof() || row != labels.size()) throw std::runtime_error("input read failed");
            if (pass) break;
            std::string extra;
            if (indices >> extra || counts.size() < 2 || !s.d)
                throw std::runtime_error("invalid fold count, classes or dimensions");
            for (const auto& entry : counts)
                if (std::count(entry.second.begin(), entry.second.end(), 0) != 0)
                    throw std::runtime_error("each fold must contain every class");
            Budget ram;
            ram.add(cache_mb + 64, mib); // solver cache and BLAS headroom
            ram.add(row, 512); // labels, fold vectors, pointers and solver state
            if (reference) {
                ram.add(nonzeros + row, 2 * sizeof(svm_node));
            } else {
                ram.add(s.features(), sizeof(double));
                ram.add(s.square() + 2ull * s.n, sizeof(svm_node));
                ram.add(s.slab(), sizeof(double));
                if (!gpu) ram.add(s.square() + s.n, sizeof(double));
            }
            check_capacity("RAM", ram.bytes, available_ram());
            if (reference) raw.resize(row);
            else x.resize(s.features());
            input.clear();
            input.seekg(0);
        }
    }
};

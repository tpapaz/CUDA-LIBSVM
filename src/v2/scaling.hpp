#pragma once

#include "data.hpp"
#include <iomanip>
#include <limits>

// The dense matrix contains training rows only. Implicit zeros participate in
// the range, and held-out rows never enter the computation, even for refitting.
struct MinMax {
    std::vector<double> low, high;

    MinMax(const Data& data, int excluded_fold)
        : low(data.s.d, std::numeric_limits<double>::max()),
          high(data.s.d, std::numeric_limits<double>::lowest()) {
        size_t row = 0;
        for (int f : data.fold) {
            if (f < 0) continue;
            const auto* x = data.x.data() + row++ * data.s.d;
            if (f == excluded_fold) continue;
            for (int j = 0; j < data.s.d; ++j) {
                low[j] = std::min(low[j], x[j]);
                high[j] = std::max(high[j], x[j]);
            }
        }
    }

    // Match svm-scale, including dropping constant features and allowing
    // values outside the fitted interval to extrapolate beyond [-1,1].
    double transform(int j, double v) const {
        if (low[j] == high[j]) return 0.;
        if (v == low[j]) return -1.;
        if (v == high[j]) return 1.;
        double result = -1. + 2. * (v - low[j]) / (high[j] - low[j]);
        if (!std::isfinite(result)) throw std::runtime_error("nonfinite scaled feature");
        return result;
    }

    void apply(const double* src, double* dst, int n) const {
        for (int i = 0; i < n; ++i) {
            for (size_t j = 0; j < low.size(); ++j)
                dst[j] = transform(int(j), src[j]);
            src += low.size();
            dst += low.size();
        }
    }

    void save(const std::string& path) const {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path);
        file << "x\n-1 1\n" << std::setprecision(17);
        for (size_t j = 0; j < low.size(); ++j)
            if (low[j] != high[j])
                file << j + 1 << ' ' << low[j] << ' ' << high[j] << '\n';
        file.close();
    }
};

// Build ordinary feature vectors for the upstream baseline or final RBF fit.
// Held-out rows are transformed just once, after model selection.
inline void feature_rows(Data& data, const double* x, const MinMax* final_range = nullptr) {
    data.rows.resize(data.labels.size());
    std::vector<double> held;
    if (final_range) held.resize(data.s.d);
    for (size_t i = 0; i < data.rows.size(); ++i) {
        auto& row = data.raw[i];
        const double* values = nullptr;
        if (data.fold[i] >= 0) {
            values = x;
            x += data.s.d;
        } else if (final_range) {
            std::fill(held.begin(), held.end(), 0.);
            for (auto node : row)
                if (node.index > 0 && node.index <= data.s.d) held[node.index-1] = node.value;
            final_range->apply(held.data(), held.data(), 1);
            values = held.data();
        }
        if (values) {
            row.clear();
            row.reserve(size_t(data.s.d) + 1);
            for (int j = 0; j < data.s.d; ++j)
                if (values[j] != 0.) row.push_back({j + 1, values[j]});
            row.push_back({-1, 0.});
        }
        data.rows[i] = row.data();
    }
}

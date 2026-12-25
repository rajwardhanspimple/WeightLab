#pragma once
#include "core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace wl {

// Direct deterministic C++ port of src/core/expertMatching.ts.
// Produces bit-for-bit identical rectangular Hungarian assignments,
// greedy fallback assignments, cosine signature distances, and coupled
// SwiGLU neuron permutations.

struct AssignmentResult {
    QVector<int> rowToCol; // length rows; -1 for unmatched rows
    QVector<int> colToRow; // length cols; -1 for unmatched cols
    double totalCost = 0.0;
};

struct ExpertSignaturePair {
    int a = -1;
    int b = -1;
    double distance = 0.0;
};

struct ExpertSignatureMatch {
    QVector<ExpertSignaturePair> pairs;
    QVector<int> unmatchedA;
    QVector<int> unmatchedB;
    QString method; // "hungarian" or "greedy"
    double totalCost = 0.0;
};

inline void validateAssignmentCost(const double* cost, int rows, int cols, int costLen) {
    require(rows >= 0 && cols >= 0, "Assignment dimensions must be non-negative");
    const std::int64_t needed = std::int64_t(rows) * std::int64_t(cols);
    require(needed <= std::numeric_limits<int>::max() && costLen >= int(needed),
            "Assignment cost buffer smaller than rows*cols");
    for (int i = 0; i < int(needed); ++i) {
        require(std::isfinite(cost[i]), "Assignment cost entry must be finite");
    }
}

// Rectangular shortest-augmenting-path Hungarian solver with u/v potentials
// (cp-algorithms formulation, solverRows <= solverCols).
// Mathematically and tie-break identical to padding dummy 0 rows up to solverCols
// because dummy rows are processed after all real rows and take leftover columns
// with 0 cost without altering real-row assignments.
inline QVector<int> solveRectangularHungarian(const std::vector<double>& a,
                                              int solverRows,
                                              int solverCols) {
    const int n = solverRows;
    const int m = solverCols;
    const int stride = m + 1;
    std::vector<double> u(std::size_t(n + 1), 0.0);
    std::vector<double> v(std::size_t(m + 1), 0.0);
    std::vector<int> p(std::size_t(m + 1), 0);
    std::vector<int> way(std::size_t(m + 1), 0);
    std::vector<double> minv(std::size_t(m + 1));
    std::vector<std::uint8_t> used(std::size_t(m + 1));

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        std::fill(minv.begin(), minv.end(), std::numeric_limits<double>::infinity());
        std::fill(used.begin(), used.end(), std::uint8_t(0));
        int j0 = 0;
        do {
            used[std::size_t(j0)] = 1;
            const int i0 = p[std::size_t(j0)];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = -1;
            const std::size_t base = std::size_t(i0) * std::size_t(stride);
            const double ui0 = u[std::size_t(i0)];
            for (int j = 1; j <= m; ++j) {
                if (used[std::size_t(j)]) continue;
                const double cur = a[base + std::size_t(j)] - ui0 - v[std::size_t(j)];
                if (cur < minv[std::size_t(j)]) {
                    minv[std::size_t(j)] = cur;
                    way[std::size_t(j)] = j0;
                }
                if (minv[std::size_t(j)] < delta) {
                    delta = minv[std::size_t(j)];
                    j1 = j;
                }
            }
            require(j1 >= 1 && std::isfinite(delta), "Hungarian solver encountered degenerate cost");
            for (int j = 0; j <= m; ++j) {
                if (used[std::size_t(j)]) {
                    u[std::size_t(p[std::size_t(j)])] += delta;
                    v[std::size_t(j)] -= delta;
                } else {
                    minv[std::size_t(j)] -= delta;
                }
            }
            j0 = j1;
        } while (p[std::size_t(j0)] != 0);
        do {
            const int j1 = way[std::size_t(j0)];
            p[std::size_t(j0)] = p[std::size_t(j1)];
            j0 = j1;
        } while (j0 != 0);
    }

    QVector<int> rowToCol(n, -1);
    for (int j = 1; j <= m; ++j) {
        if (p[std::size_t(j)] != 0) {
            rowToCol[p[std::size_t(j)] - 1] = j - 1;
        }
    }
    return rowToCol;
}

inline AssignmentResult hungarianAssignment(const double* cost, int rows, int cols, int costLen) {
    validateAssignmentCost(cost, rows, cols, costLen);
    AssignmentResult res;
    res.rowToCol.fill(-1, rows);
    res.colToRow.fill(-1, cols);
    if (rows == 0 || cols == 0) return res;

    const bool transposed = rows > cols;
    const int solverRows = transposed ? cols : rows;
    const int solverCols = transposed ? rows : cols;

    double minCost = std::numeric_limits<double>::infinity();
    const int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        if (cost[i] < minCost) minCost = cost[i];
    }

    const int stride = solverCols + 1;
    std::vector<double> a(std::size_t(solverRows + 1) * std::size_t(stride), 0.0);
    for (int i = 1; i <= solverRows; ++i) {
        for (int j = 1; j <= solverCols; ++j) {
            const double orig = transposed
                ? cost[(j - 1) * cols + (i - 1)]
                : cost[(i - 1) * cols + (j - 1)];
            a[std::size_t(i) * std::size_t(stride) + std::size_t(j)] = orig - minCost;
        }
    }

    const QVector<int> solverRowToCol = solveRectangularHungarian(a, solverRows, solverCols);
    std::vector<std::uint8_t> seenCol(std::size_t(cols), 0);
    for (int sr = 0; sr < solverRows; ++sr) {
        const int sc = solverRowToCol[sr];
        require(sc >= 0 && sc < solverCols, "hungarianAssignment: solver left row unassigned");
        const int r = transposed ? sc : sr;
        const int c = transposed ? sr : sc;
        require(res.rowToCol[r] == -1 && !seenCol[std::size_t(c)],
                "hungarianAssignment: solver produced a colliding assignment");
        res.rowToCol[r] = c;
        res.colToRow[c] = r;
        seenCol[std::size_t(c)] = 1;
    }

    double totalCost = 0.0;
    for (int r = 0; r < rows; ++r) {
        const int c = res.rowToCol[r];
        if (c >= 0) totalCost += cost[r * cols + c];
    }
    res.totalCost = totalCost;
    return res;
}

inline AssignmentResult hungarianAssignment(const QVector<double>& cost, int rows, int cols) {
    return hungarianAssignment(cost.constData(), rows, cols, cost.size());
}

inline AssignmentResult greedyAssignment(const double* cost, int rows, int cols, int costLen) {
    validateAssignmentCost(cost, rows, cols, costLen);
    AssignmentResult res;
    res.rowToCol.fill(-1, rows);
    res.colToRow.fill(-1, cols);
    if (rows == 0 || cols == 0) return res;

    const int total = rows * cols;
    std::vector<int> indices(static_cast<std::size_t>(total));
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](int x, int y) {
        if (cost[x] != cost[y]) return cost[x] < cost[y];
        const int rx = x / cols, ry = y / cols;
        if (rx != ry) return rx < ry;
        return (x % cols) < (y % cols);
    });

    double totalCost = 0.0;
    for (int idx : indices) {
        const int r = idx / cols;
        const int c = idx % cols;
        if (res.rowToCol[r] != -1 || res.colToRow[c] != -1) continue;
        res.rowToCol[r] = c;
        res.colToRow[c] = r;
        totalCost += cost[idx];
    }
    res.totalCost = totalCost;
    return res;
}

inline double signatureDistance(const double* a, int lenA, const double* b, int lenB) {
    const int len = std::min(lenA, lenB);
    double dot = 0.0, normA2 = 0.0, normB2 = 0.0;
    for (int i = 0; i < len; ++i) {
        const double x = std::isfinite(a[i]) ? a[i] : 0.0;
        const double y = std::isfinite(b[i]) ? b[i] : 0.0;
        dot += x * y;
        normA2 += x * x;
        normB2 += y * y;
    }
    const bool aZero = (normA2 == 0.0);
    const bool bZero = (normB2 == 0.0);
    if (aZero && bZero) return 0.0;
    if (aZero || bZero) return 1.0;
    double cosVal = dot / (std::sqrt(normA2) * std::sqrt(normB2));
    if (cosVal > 1.0) cosVal = 1.0;
    else if (cosVal < -1.0) cosVal = -1.0;
    return 1.0 - cosVal;
}

inline ExpertSignatureMatch matchExpertsBySignature(const QVector<QVector<double>>& sigA,
                                                    const QVector<QVector<double>>& sigB,
                                                    int maxExactSize = 512) {
    require(maxExactSize >= 0, "maxExactSize must be non-negative");
    const int rows = sigA.size();
    const int cols = sigB.size();
    QVector<double> cost(rows * cols, 0.0);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            cost[i * cols + j] = signatureDistance(
                sigA[i].constData(), sigA[i].size(),
                sigB[j].constData(), sigB[j].size());
        }
    }
    const bool useHungarian = std::max(rows, cols) <= maxExactSize;
    const AssignmentResult sol = useHungarian
        ? hungarianAssignment(cost.constData(), rows, cols, cost.size())
        : greedyAssignment(cost.constData(), rows, cols, cost.size());

    ExpertSignatureMatch out;
    out.method = useHungarian ? QStringLiteral("hungarian") : QStringLiteral("greedy");
    out.totalCost = sol.totalCost;
    for (int i = 0; i < rows; ++i) {
        const int j = sol.rowToCol[i];
        if (j >= 0) out.pairs.push_back({i, j, cost[i * cols + j]});
        else out.unmatchedA.push_back(i);
    }
    for (int j = 0; j < cols; ++j) {
        if (sol.colToRow[j] == -1) out.unmatchedB.push_back(j);
    }
    return out;
}

// Gather row blocks by a full permutation `perm` (length rowsCount):
// out row `dest` = input row `perm[dest]`.
inline QVector<double> applyNeuronPermutation(const QVector<double>& rows,
                                              int rowsCount,
                                              int rowLength,
                                              const QVector<int>& perm) {
    require(rowsCount >= 0 && rowLength >= 0, "Neuron permutation dimensions must be non-negative");
    require(rows.size() == rowsCount * rowLength, "Neuron permutation buffer size mismatch");
    require(perm.size() == rowsCount, "Neuron permutation length mismatch");
    std::vector<std::uint8_t> seen(std::size_t(rowsCount), 0);
    for (int i = 0; i < rowsCount; ++i) {
        const int p = perm[i];
        require(p >= 0 && p < rowsCount, "Neuron permutation index out of range");
        require(!seen[std::size_t(p)], "Neuron permutation contains duplicate index");
        seen[std::size_t(p)] = 1;
    }
    QVector<double> out(rows.size(), 0.0);
    for (int dest = 0; dest < rowsCount; ++dest) {
        const int src = perm[dest];
        std::copy_n(rows.constData() + src * rowLength, rowLength, out.data() + dest * rowLength);
    }
    return out;
}

// Coupled SwiGLU neuron selection/permutation:
// Applies ONE shared mapping `neuronMap` (length targetF; entries in [0, srcF) or -1 for zero-pad)
// coherently across gate rows [F, H], up rows [F, H], and down columns [H, F].
inline void applyCoupledSwiGLUNeuronMap(const QVector<double>& srcGate,
                                        const QVector<double>& srcUp,
                                        const QVector<double>& srcDown,
                                        int srcF,
                                        int hidden,
                                        const QVector<int>& neuronMap,
                                        QVector<double>& dstGate,
                                        QVector<double>& dstUp,
                                        QVector<double>& dstDown) {
    const int dstF = neuronMap.size();
    require(srcF > 0 && hidden > 0 && dstF > 0, "Invalid SwiGLU neuron map geometry");
    require(srcGate.size() == srcF * hidden && srcUp.size() == srcF * hidden &&
            srcDown.size() == hidden * srcF, "Source SwiGLU weight size mismatch");

    std::vector<std::uint8_t> used(std::size_t(srcF), 0);
    for (int k = 0; k < dstF; ++k) {
        const int sk = neuronMap[k];
        if (sk == -1) continue;
        require(sk >= 0 && sk < srcF, "Coupled SwiGLU neuronMap index out of range");
        require(!used[std::size_t(sk)], "Coupled SwiGLU neuronMap contains duplicate source neuron");
        used[std::size_t(sk)] = 1;
    }

    dstGate.fill(0.0, dstF * hidden);
    dstUp.fill(0.0, dstF * hidden);
    dstDown.fill(0.0, hidden * dstF);

    for (int k = 0; k < dstF; ++k) {
        const int sk = neuronMap[k];
        if (sk < 0) continue;
        std::copy_n(srcGate.constData() + sk * hidden, hidden, dstGate.data() + k * hidden);
        std::copy_n(srcUp.constData() + sk * hidden, hidden, dstUp.data() + k * hidden);
        for (int h = 0; h < hidden; ++h) {
            dstDown[h * dstF + k] = srcDown[h * srcF + sk];
        }
    }
}

} // namespace wl

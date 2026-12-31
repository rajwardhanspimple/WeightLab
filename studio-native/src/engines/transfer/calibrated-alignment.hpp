#pragma once
#include "../../core.hpp"
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace wl {
namespace calibrated {

struct PairedCalibration {
    std::vector<double> srcAct; // [tokens * dSrc]
    std::vector<double> tgtAct; // [tokens * dTgt]
    int tokens = 0;
    int dSrc = 0;
    int dTgt = 0;
    QString fileSha256;
    QString calibrationDataset;
    QString sourceCheckpoint;
    QString targetCheckpoint;
    QString tensorName;
};

struct ProcrustesFit {
    std::vector<double> T; // [dSrc * dTgt] row-major
    double residual = 0.0;
    double orthogonalityError = 0.0;
    QString mode = "orthogonal";
    int rankUsed = 0;
};

struct HungarianResult {
    std::vector<int> rowToCol;
    std::vector<int> colToRow;
    double totalCost = 0.0;
};

struct AlignedExpertWeights {
    std::vector<double> gate; // [tgtFfn * tgtH]
    std::vector<double> up;   // [tgtFfn * tgtH]
    std::vector<double> down; // [tgtH * tgtFfn]
    double hungarianTotalCost = 0.0;
    int matchedNeurons = 0;
};

struct NativeExportReceipt {
    QString path;
    QString fileSha256;
    QString dtype;
    QString gateSha256;
    QString upSha256;
    QString downSha256;
    U64 totalBytes = 0;
    int hidden = 0;
    int intermediate = 0;
};

inline QString sha256Hex(const QByteArray& bytes) {
    return QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
}

inline quint16 encodeBF16(double v) {
    float f = static_cast<float>(v);
    quint32 bits = 0;
    std::memcpy(&bits, &f, 4);
    quint32 lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<quint16>(bits >> 16);
}

inline quint16 encodeF16(double v) {
    float f = static_cast<float>(v);
    quint32 bits = 0;
    std::memcpy(&bits, &f, 4);
    quint32 sign = (bits >> 16) & 0x8000u;
    int exp = int((bits >> 23) & 0xffu) - 127 + 15;
    quint32 mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<quint16>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<quint16>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<quint16>(sign | 0x7c00u);
    return static_cast<quint16>(sign | (quint32(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline QByteArray encodeFloatBuffer(const std::vector<double>& vals, const QString& dtype) {
    if (dtype == "F32") {
        QByteArray out(int(vals.size() * 4), Qt::Uninitialized);
        for (size_t i = 0; i < vals.size(); ++i) {
            float f = static_cast<float>(vals[i]);
            quint32 bits = 0;
            std::memcpy(&bits, &f, 4);
            qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(out.data() + i * 4));
        }
        return out;
    }
    require(dtype == "BF16" || dtype == "F16", "Unsupported native float export dtype: " + dtype);
    QByteArray out(int(vals.size() * 2), Qt::Uninitialized);
    for (size_t i = 0; i < vals.size(); ++i) {
        quint16 h = (dtype == "BF16") ? encodeBF16(vals[i]) : encodeF16(vals[i]);
        qToLittleEndian<quint16>(h, reinterpret_cast<uchar*>(out.data() + i * 2));
    }
    return out;
}

inline std::vector<double> mulDense(const std::vector<double>& A, int rA, int cA,
                                    const std::vector<double>& B, int cB) {
    std::vector<double> out(size_t(rA) * size_t(cB), 0.0);
    for (int i = 0; i < rA; ++i) {
        const size_t aOff = size_t(i) * cA;
        const size_t oOff = size_t(i) * cB;
        for (int k = 0; k < cA; ++k) {
            const double aik = A[aOff + k];
            if (aik == 0.0) continue;
            const size_t bOff = size_t(k) * cB;
            for (int j = 0; j < cB; ++j) {
                out[oOff + j] += aik * B[bOff + j];
            }
        }
    }
    return out;
}

inline std::vector<double> transposeDense(const std::vector<double>& A, int rows, int cols) {
    std::vector<double> out(size_t(rows) * size_t(cols), 0.0);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            out[size_t(j) * rows + i] = A[size_t(i) * cols + j];
        }
    }
    return out;
}

// Householder tridiagonalization (tred2) + implicit QL with Wilkinson shifts (tql2).
// Handles arbitrary symmetric dimension d (no 256 cap).
inline void symmetricEigh(const std::vector<double>& matrix, int d,
                          std::vector<double>& valuesOut,
                          std::vector<double>& vectorsOut) {
    require(d >= 1 && matrix.size() == size_t(d) * size_t(d), "symmetricEigh: invalid matrix shape");
    std::vector<double> Z(size_t(d) * size_t(d), 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = i; j < d; ++j) {
            double v = (i == j) ? matrix[size_t(i) * d + j]
                                : 0.5 * (matrix[size_t(i) * d + j] + matrix[size_t(j) * d + i]);
            require(std::isfinite(v), "symmetricEigh: non-finite entry");
            Z[size_t(i) * d + j] = v;
            Z[size_t(j) * d + i] = v;
        }
    }

    std::vector<double> diag(d, 0.0), off(d, 0.0);
    for (int i = d - 1; i > 0; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::abs(Z[size_t(i) * d + k]);
            if (scale == 0.0) {
                off[i] = Z[size_t(i) * d + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    Z[size_t(i) * d + k] /= scale;
                    h += Z[size_t(i) * d + k] * Z[size_t(i) * d + k];
                }
                double f = Z[size_t(i) * d + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                off[i] = scale * g;
                h -= f * g;
                Z[size_t(i) * d + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    Z[size_t(j) * d + i] = Z[size_t(i) * d + j] / h;
                    double gSum = 0.0;
                    for (int k = 0; k <= j; ++k) gSum += Z[size_t(j) * d + k] * Z[size_t(i) * d + k];
                    for (int k = j + 1; k <= l; ++k) gSum += Z[size_t(k) * d + j] * Z[size_t(i) * d + k];
                    off[j] = gSum / h;
                    f += off[j] * Z[size_t(i) * d + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    double fVal = Z[size_t(i) * d + j];
                    double gVal = off[j] - hh * fVal;
                    off[j] = gVal;
                    for (int k = 0; k <= j; ++k) {
                        Z[size_t(j) * d + k] -= fVal * off[k] + gVal * Z[size_t(i) * d + k];
                    }
                }
            }
        } else {
            off[i] = Z[size_t(i) * d + l];
        }
        diag[i] = h;
    }
    diag[0] = 0.0;
    off[0] = 0.0;

    for (int i = 0; i < d; ++i) {
        int l = i - 1;
        if (diag[i] != 0.0) {
            for (int j = 0; j <= l; ++j) {
                double gSum = 0.0;
                for (int k = 0; k <= l; ++k) gSum += Z[size_t(i) * d + k] * Z[size_t(k) * d + j];
                for (int k = 0; k <= l; ++k) Z[size_t(k) * d + j] -= gSum * Z[size_t(k) * d + i];
            }
        }
        diag[i] = Z[size_t(i) * d + i];
        Z[size_t(i) * d + i] = 1.0;
        for (int j = 0; j <= l; ++j) {
            Z[size_t(j) * d + i] = 0.0;
            Z[size_t(i) * d + j] = 0.0;
        }
    }

    for (int i = 1; i < d; ++i) off[i - 1] = off[i];
    off[d - 1] = 0.0;

    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < d; ++l) {
        int iter = 0;
        while (true) {
            int m = l;
            for (; m < d - 1; ++m) {
                double dd = std::abs(diag[m]) + std::abs(diag[m + 1]);
                if (std::abs(off[m]) <= eps * dd) break;
            }
            if (m == l) break;
            require(++iter <= 100, "symmetricEigh: implicit QL did not converge");
            double g = (diag[l + 1] - diag[l]) / (2.0 * off[l]);
            double r = std::hypot(g, 1.0);
            g = diag[m] - diag[l] + off[l] / (g + (g >= 0.0 ? std::abs(r) : -std::abs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * off[i];
                double b = c * off[i];
                r = std::hypot(f, g);
                off[i + 1] = r;
                if (r == 0.0) {
                    diag[i + 1] -= p;
                    off[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = diag[i + 1] - p;
                r = (diag[i] - g) * s + 2.0 * c * b;
                p = s * r;
                diag[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < d; ++k) {
                    size_t idx = size_t(k) * d + i;
                    f = Z[idx + 1];
                    Z[idx + 1] = s * Z[idx] + c * f;
                    Z[idx] = c * Z[idx] - s * f;
                }
            }
            if (r == 0.0 && iter > 0) continue;
            diag[l] -= p;
            off[l] = g;
            off[m] = 0.0;
        }
    }

    std::vector<int> order(d);
    for (int i = 0; i < d; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return diag[a] != diag[b] ? diag[a] > diag[b] : a < b;
    });
    valuesOut.assign(d, 0.0);
    vectorsOut.assign(size_t(d) * size_t(d), 0.0);
    for (int col = 0; col < d; ++col) {
        int src = order[col];
        valuesOut[col] = diag[src];
        for (int row = 0; row < d; ++row) {
            vectorsOut[size_t(row) * d + col] = Z[size_t(row) * d + src];
        }
    }
}

struct ThinQrResult {
    std::vector<double> Q; // [rows * r]
    std::vector<double> R; // [r * cols]
    int r = 0;
};

inline ThinQrResult thinQrMgs(const std::vector<double>& A, int rows, int cols, double tol = 1e-12) {
    int maxR = std::min(rows, cols);
    std::vector<std::vector<double>> qCols;
    std::vector<std::vector<double>> rRows;

    for (int j = 0; j < cols; ++j) {
        std::vector<double> v(rows, 0.0);
        for (int i = 0; i < rows; ++i) v[i] = A[size_t(i) * cols + j];
        std::vector<double> coeffs(qCols.size(), 0.0);
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t k = 0; k < qCols.size(); ++k) {
                double dot = 0.0;
                const auto& q = qCols[k];
                for (int i = 0; i < rows; ++i) dot += v[i] * q[i];
                coeffs[k] += dot;
                if (dot != 0.0) {
                    for (int i = 0; i < rows; ++i) v[i] -= dot * q[i];
                }
            }
        }
        double normSq = 0.0;
        for (int i = 0; i < rows; ++i) normSq += v[i] * v[i];
        double norm = std::sqrt(normSq);
        for (size_t k = 0; k < qCols.size(); ++k) rRows[k][j] = coeffs[k];
        if (norm > tol && int(qCols.size()) < maxR) {
            double inv = 1.0 / norm;
            for (int i = 0; i < rows; ++i) v[i] *= inv;
            qCols.push_back(std::move(v));
            std::vector<double> rRow(cols, 0.0);
            rRow[j] = norm;
            rRows.push_back(std::move(rRow));
        }
    }

    ThinQrResult out;
    out.r = int(qCols.size());
    out.Q.assign(size_t(rows) * out.r, 0.0);
    out.R.assign(size_t(out.r) * cols, 0.0);
    for (int k = 0; k < out.r; ++k) {
        for (int i = 0; i < rows; ++i) out.Q[size_t(i) * out.r + k] = qCols[k][i];
        for (int j = 0; j < cols; ++j) out.R[size_t(k) * cols + j] = rRows[k][j];
    }
    return out;
}

struct HouseholderSet {
    std::vector<std::vector<double>> vs;
    std::vector<double> betas;
    std::vector<double> signs;
};

inline HouseholderSet householderFromOrthonormalCols(const std::vector<double>& U, int n, int r) {
    std::vector<double> work = U;
    HouseholderSet hh;
    hh.vs.resize(r);
    hh.betas.assign(r, 0.0);
    hh.signs.assign(r, 1.0);

    for (int k = 0; k < r; ++k) {
        int len = n - k;
        std::vector<double> v(len, 0.0);
        double normSq = 0.0;
        for (int i = 0; i < len; ++i) {
            v[i] = work[size_t(k + i) * r + k];
            normSq += v[i] * v[i];
        }
        double norm = std::sqrt(normSq);
        if (norm == 0.0) {
            hh.vs[k] = std::move(v);
            continue;
        }
        double s = (v[0] >= 0.0) ? -norm : norm;
        hh.signs[k] = (s >= 0.0) ? 1.0 : -1.0;
        v[0] -= s;
        double vNormSq = 0.0;
        for (int i = 0; i < len; ++i) vNormSq += v[i] * v[i];
        double beta = (vNormSq > 0.0) ? (2.0 / vNormSq) : 0.0;
        hh.betas[k] = beta;
        if (beta != 0.0) {
            for (int col = k + 1; col < r; ++col) {
                double dot = 0.0;
                for (int i = 0; i < len; ++i) dot += v[i] * work[size_t(k + i) * r + col];
                double scale = beta * dot;
                if (scale != 0.0) {
                    for (int i = 0; i < len; ++i) work[size_t(k + i) * r + col] -= scale * v[i];
                }
            }
        }
        hh.vs[k] = std::move(v);
    }
    return hh;
}

inline std::vector<double> completeSemiOrthogonalPolar(const std::vector<double>& Ur,
                                                       const std::vector<double>& Vr,
                                                       int rows, int cols, int r) {
    std::vector<double> T(size_t(rows) * cols, 0.0);
    int k = std::min(rows, cols);
    if (r == 0) {
        for (int i = 0; i < k; ++i) T[size_t(i) * cols + i] = 1.0;
        return T;
    }

    auto hhU = householderFromOrthonormalCols(Ur, rows, r);
    auto hhV = householderFromOrthonormalCols(Vr, cols, r);

    for (int i = 0; i < k; ++i) {
        T[size_t(i) * cols + i] = (i < r) ? (hhU.signs[i] * hhV.signs[i]) : 1.0;
    }

    for (int step = r - 1; step >= 0; --step) {
        double beta = hhU.betas[step];
        if (beta == 0.0) continue;
        const auto& v = hhU.vs[step];
        int len = rows - step;
        std::vector<double> w(cols, 0.0);
        for (int i = 0; i < len; ++i) {
            double vi = v[i];
            if (vi == 0.0) continue;
            size_t rowOff = size_t(step + i) * cols;
            for (int j = 0; j < cols; ++j) w[j] += vi * T[rowOff + j];
        }
        for (int i = 0; i < len; ++i) {
            double factor = beta * v[i];
            if (factor == 0.0) continue;
            size_t rowOff = size_t(step + i) * cols;
            for (int j = 0; j < cols; ++j) T[rowOff + j] -= factor * w[j];
        }
    }

    for (int step = r - 1; step >= 0; --step) {
        double beta = hhV.betas[step];
        if (beta == 0.0) continue;
        const auto& v = hhV.vs[step];
        int len = cols - step;
        for (int i = 0; i < rows; ++i) {
            size_t rowOff = size_t(i) * cols + step;
            double dot = 0.0;
            for (int j = 0; j < len; ++j) dot += T[rowOff + j] * v[j];
            double scale = beta * dot;
            if (scale != 0.0) {
                for (int j = 0; j < len; ++j) T[rowOff + j] -= scale * v[j];
            }
        }
    }
    return T;
}

inline void smallThinSvd(const std::vector<double>& C, int rows, int cols,
                         std::vector<double>& U, std::vector<double>& S, std::vector<double>& Vt, int& kOut) {
    int k = std::min(rows, cols);
    kOut = k;
    U.assign(size_t(rows) * k, 0.0);
    Vt.assign(size_t(k) * cols, 0.0);
    S.assign(k, 0.0);

    if (rows <= cols) {
        std::vector<double> G(size_t(rows) * rows, 0.0);
        for (int i = 0; i < rows; ++i) {
            for (int j = i; j < rows; ++j) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) acc += C[size_t(i) * cols + c] * C[size_t(j) * cols + c];
                G[size_t(i) * rows + j] = acc;
                G[size_t(j) * rows + i] = acc;
            }
        }
        std::vector<double> vals, vecs;
        symmetricEigh(G, rows, vals, vecs);
        for (int i = 0; i < k; ++i) S[i] = std::sqrt(std::max(vals[i], 0.0));
        U = vecs;
        double tol = S[0] * std::sqrt(double(std::max(rows, cols)) * std::numeric_limits<double>::epsilon());
        for (int i = 0; i < k; ++i) {
            if (S[i] > tol) {
                double inv = 1.0 / S[i];
                for (int r = 0; r < rows; ++r) {
                    double ur = vecs[size_t(r) * rows + i];
                    if (ur == 0.0) continue;
                    for (int j = 0; j < cols; ++j) Vt[size_t(i) * cols + j] += ur * C[size_t(r) * cols + j] * inv;
                }
            }
        }
    } else {
        std::vector<double> G(size_t(cols) * cols, 0.0);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < cols; ++i) {
                double ci = C[size_t(r) * cols + i];
                if (ci == 0.0) continue;
                for (int j = i; j < cols; ++j) G[size_t(i) * cols + j] += ci * C[size_t(r) * cols + j];
            }
        }
        for (int i = 0; i < cols; ++i)
            for (int j = i + 1; j < cols; ++j) G[size_t(j) * cols + i] = G[size_t(i) * cols + j];
        std::vector<double> vals, vecs;
        symmetricEigh(G, cols, vals, vecs);
        for (int i = 0; i < k; ++i) S[i] = std::sqrt(std::max(vals[i], 0.0));
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < cols; ++j) Vt[size_t(i) * cols + j] = vecs[size_t(j) * cols + i];
        double tol = S[0] * std::sqrt(double(std::max(rows, cols)) * std::numeric_limits<double>::epsilon());
        for (int i = 0; i < k; ++i) {
            if (S[i] > tol) {
                double inv = 1.0 / S[i];
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) acc += C[size_t(r) * cols + c] * Vt[size_t(i) * cols + c];
                    U[size_t(r) * k + i] = acc * inv;
                }
            }
        }
    }
}

inline std::vector<double> smallRegSymPow(const std::vector<double>& A, int r, double lambda, double power) {
    std::vector<double> reg = A;
    for (int i = 0; i < r; ++i) reg[size_t(i) * r + i] += lambda;
    std::vector<double> vals, vecs;
    symmetricEigh(reg, r, vals, vecs);
    std::vector<double> scaled(r, 0.0);
    for (int i = 0; i < r; ++i) scaled[i] = std::pow(std::max(vals[i], lambda), power);
    std::vector<double> out(size_t(r) * r, 0.0);
    for (int i = 0; i < r; ++i) {
        for (int j = i; j < r; ++j) {
            double acc = 0.0;
            for (int l = 0; l < r; ++l) acc += vecs[size_t(i) * r + l] * scaled[l] * vecs[size_t(j) * r + l];
            out[size_t(i) * r + j] = acc;
            out[size_t(j) * r + i] = acc;
        }
    }
    return out;
}

inline double semiOrthogonalityError(const std::vector<double>& T, int dSrc, int dTgt) {
    double orthSq = 0.0;
    if (dSrc <= dTgt) {
        for (int i = 0; i < dSrc; ++i) {
            for (int j = i; j < dSrc; ++j) {
                double acc = 0.0;
                for (int c = 0; c < dTgt; ++c) acc += T[size_t(i) * dTgt + c] * T[size_t(j) * dTgt + c];
                double diff = acc - (i == j ? 1.0 : 0.0);
                orthSq += (i == j) ? diff * diff : 2.0 * diff * diff;
            }
        }
    } else {
        std::vector<double> G(size_t(dTgt) * dTgt, 0.0);
        for (int r = 0; r < dSrc; ++r) {
            const size_t tOff = size_t(r) * dTgt;
            for (int i = 0; i < dTgt; ++i) {
                double ti = T[tOff + i];
                if (ti == 0.0) continue;
                const size_t gOff = size_t(i) * dTgt;
                for (int j = i; j < dTgt; ++j) G[gOff + j] += ti * T[tOff + j];
            }
        }
        for (int i = 0; i < dTgt; ++i) {
            for (int j = i; j < dTgt; ++j) {
                double diff = G[size_t(i) * dTgt + j] - (i == j ? 1.0 : 0.0);
                orthSq += (i == j) ? diff * diff : 2.0 * diff * diff;
            }
        }
    }
    return std::sqrt(orthSq);
}

inline double activationResidual(const std::vector<double>& srcAct, const std::vector<double>& tgtAct,
                                 const std::vector<double>& T, int tokens, int dSrc, int dTgt) {
    double numSq = 0.0, denSq = 0.0;
    std::vector<double> pred(dTgt, 0.0);
    for (int tok = 0; tok < tokens; ++tok) {
        std::fill(pred.begin(), pred.end(), 0.0);
        const size_t sOff = size_t(tok) * dSrc;
        const size_t tOff = size_t(tok) * dTgt;
        for (int i = 0; i < dSrc; ++i) {
            double sv = srcAct[sOff + i];
            if (sv == 0.0) continue;
            const size_t rOff = size_t(i) * dTgt;
            for (int j = 0; j < dTgt; ++j) pred[j] += sv * T[rOff + j];
        }
        for (int j = 0; j < dTgt; ++j) {
            double tv = tgtAct[tOff + j];
            double diff = pred[j] - tv;
            numSq += diff * diff;
            denSq += tv * tv;
        }
    }
    return denSq > 0.0 ? std::sqrt(numSq / denSq) : (numSq == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
}

inline bool hasNonZeroEnergy(const std::vector<double>& v) {
    for (double x : v) {
        if (x != 0.0 && std::isfinite(x)) return true;
    }
    return false;
}

inline bool isCalibrationVerified(const ProcrustesFit& fit,
                                  const std::vector<double>& srcAct,
                                  const std::vector<double>& tgtAct) {
    return fit.rankUsed > 0 &&
           std::isfinite(fit.residual) &&
           hasNonZeroEnergy(srcAct) &&
           hasNonZeroEnergy(tgtAct);
}

inline ProcrustesFit solveRectangularProcrustes(const std::vector<double>& srcAct,
                                                const std::vector<double>& tgtAct,
                                                int tokens, int dSrc, int dTgt,
                                                const QString& mode = "orthogonal",
                                                double ridge = 1e-4) {
    require(tokens >= 1 && dSrc >= 1 && dTgt >= 1, "Invalid Procrustes dimensions");
    require(mode != "cca", "Procrustes transport mode 'cca' is not supported; use 'orthogonal' or 'whitened'");
    require(mode == "orthogonal" || mode == "whitened",
            "Unsupported Procrustes transport mode: " + mode + " (expected 'orthogonal' or 'whitened')");
    require(std::isfinite(ridge) && ridge >= 0.0, "Procrustes ridge must be a finite non-negative number");
    require(srcAct.size() == size_t(tokens) * dSrc && tgtAct.size() == size_t(tokens) * dTgt,
            "Activation buffer size mismatch");
    for (double v : srcAct) require(std::isfinite(v), "Non-finite source calibration activation");
    for (double v : tgtAct) require(std::isfinite(v), "Non-finite target calibration activation");

    ProcrustesFit out;
    out.mode = mode;

    const int minDim = std::min(dSrc, dTgt);
    if (tokens < minDim) {
        // Exact low-rank thin QR + Householder completion (fast even for 7168x2048).
        auto HsT = transposeDense(srcAct, tokens, dSrc);
        auto HtT = transposeDense(tgtAct, tokens, dTgt);
        auto qrS = thinQrMgs(HsT, dSrc, tokens);
        auto qrT = thinQrMgs(HtT, dTgt, tokens);
        if (qrS.r == 0 || qrT.r == 0) {
            out.T = completeSemiOrthogonalPolar({}, {}, dSrc, dTgt, 0);
            out.residual = activationResidual(srcAct, tgtAct, out.T, tokens, dSrc, dTgt);
            out.orthogonalityError = semiOrthogonalityError(out.T, dSrc, dTgt);
            out.rankUsed = 0;
            return out;
        }

        auto RtT = transposeDense(qrT.R, qrT.r, tokens);
        auto M = mulDense(qrS.R, qrS.r, tokens, RtT, qrT.r);

        if (mode == "whitened") {
            auto RsT = transposeDense(qrS.R, qrS.r, tokens);
            auto Gs = mulDense(qrS.R, qrS.r, tokens, RsT, qrS.r);
            double trS = 0.0;
            for (int i = 0; i < qrS.r; ++i) trS += Gs[size_t(i) * qrS.r + i];
            double lamS = std::max(1e-12, ridge * (trS / qrS.r));
            auto GsInvSqrt = smallRegSymPow(Gs, qrS.r, lamS, -0.5);
            M = mulDense(GsInvSqrt, qrS.r, qrS.r, M, qrT.r);
        }

        std::vector<double> Um, S, Vmt;
        int km = 0;
        smallThinSvd(M, qrS.r, qrT.r, Um, S, Vmt, km);
        double tol = S[0] * std::sqrt(double(std::max(dSrc, dTgt)) * std::numeric_limits<double>::epsilon());
        int r = 0;
        while (r < km && S[r] > tol) ++r;

        std::vector<double> UmR(size_t(qrS.r) * r, 0.0), VmR(size_t(qrT.r) * r, 0.0);
        for (int i = 0; i < qrS.r; ++i)
            for (int c = 0; c < r; ++c) UmR[size_t(i) * r + c] = Um[size_t(i) * km + c];
        for (int c = 0; c < r; ++c)
            for (int j = 0; j < qrT.r; ++j) VmR[size_t(j) * r + c] = Vmt[size_t(c) * qrT.r + j];

        auto Ur = mulDense(qrS.Q, dSrc, qrS.r, UmR, r);
        auto Vr = mulDense(qrT.Q, dTgt, qrT.r, VmR, r);
        out.T = completeSemiOrthogonalPolar(Ur, Vr, dSrc, dTgt, r);
        out.residual = activationResidual(srcAct, tgtAct, out.T, tokens, dSrc, dTgt);
        out.orthogonalityError = semiOrthogonalityError(out.T, dSrc, dTgt);
        out.rankUsed = r;
        return out;
    }

    // Dense cross-covariance path: C = H_src^T H_tgt [dSrc x dTgt].
    std::vector<double> C(size_t(dSrc) * dTgt, 0.0);
    for (int tok = 0; tok < tokens; ++tok) {
        const size_t sOff = size_t(tok) * dSrc;
        const size_t tOff = size_t(tok) * dTgt;
        for (int i = 0; i < dSrc; ++i) {
            double sv = srcAct[sOff + i];
            if (sv == 0.0) continue;
            const size_t cOff = size_t(i) * dTgt;
            for (int j = 0; j < dTgt; ++j) C[cOff + j] += sv * tgtAct[tOff + j];
        }
    }

    if (mode == "whitened") {
        std::vector<double> Gs(size_t(dSrc) * dSrc, 0.0);
        for (int tok = 0; tok < tokens; ++tok) {
            const size_t sOff = size_t(tok) * dSrc;
            for (int i = 0; i < dSrc; ++i) {
                double si = srcAct[sOff + i];
                if (si == 0.0) continue;
                for (int j = i; j < dSrc; ++j) Gs[size_t(i) * dSrc + j] += si * srcAct[sOff + j];
            }
        }
        for (int i = 0; i < dSrc; ++i)
            for (int j = i + 1; j < dSrc; ++j) Gs[size_t(j) * dSrc + i] = Gs[size_t(i) * dSrc + j];
        double trS = 0.0;
        for (int i = 0; i < dSrc; ++i) trS += Gs[size_t(i) * dSrc + i];
        double lamS = std::max(1e-12, ridge * (trS / dSrc));
        auto GsInvSqrt = smallRegSymPow(Gs, dSrc, lamS, -0.5);
        C = mulDense(GsInvSqrt, dSrc, dSrc, C, dTgt);
    }

    std::vector<double> U, S, Vt;
    int k = 0;
    smallThinSvd(C, dSrc, dTgt, U, S, Vt, k);
    double tol = S[0] * std::sqrt(double(std::max(dSrc, dTgt)) * std::numeric_limits<double>::epsilon());
    int r = 0;
    while (r < k && S[r] > tol) ++r;
    if (r < k) {
        std::vector<double> Ur(size_t(dSrc) * r, 0.0), Vr(size_t(dTgt) * r, 0.0);
        for (int i = 0; i < dSrc; ++i)
            for (int c = 0; c < r; ++c) Ur[size_t(i) * r + c] = U[size_t(i) * k + c];
        for (int c = 0; c < r; ++c)
            for (int j = 0; j < dTgt; ++j) Vr[size_t(j) * r + c] = Vt[size_t(c) * dTgt + j];
        out.T = completeSemiOrthogonalPolar(Ur, Vr, dSrc, dTgt, r);
    } else {
        out.T = mulDense(U, dSrc, k, Vt, dTgt);
    }
    out.residual = activationResidual(srcAct, tgtAct, out.T, tokens, dSrc, dTgt);
    out.orthogonalityError = semiOrthogonalityError(out.T, dSrc, dTgt);
    out.rankUsed = r;
    return out;
}

// Exact rectangular Hungarian algorithm (u/v potentials, O(n^3)).
inline HungarianResult hungarianAssignment(const std::vector<double>& cost, int rows, int cols) {
    require(rows >= 0 && cols >= 0 && cost.size() >= size_t(rows) * cols, "Invalid Hungarian cost matrix");
    HungarianResult res;
    res.rowToCol.assign(rows, -1);
    res.colToRow.assign(cols, -1);
    if (rows == 0 || cols == 0) return res;

    bool transposed = rows > cols;
    int sRows = transposed ? cols : rows;
    int sCols = transposed ? rows : cols;
    int n = sCols;

    double minCost = std::numeric_limits<double>::infinity();
    for (int i = 0; i < rows * cols; ++i) {
        require(std::isfinite(cost[i]), "Non-finite Hungarian cost");
        if (cost[i] < minCost) minCost = cost[i];
    }

    int stride = n + 1;
    std::vector<double> a(size_t(stride) * stride, 0.0);
    for (int i = 1; i <= sRows; ++i) {
        for (int j = 1; j <= sCols; ++j) {
            double orig = transposed ? cost[size_t(j - 1) * cols + (i - 1)]
                                     : cost[size_t(i - 1) * cols + (j - 1)];
            a[size_t(i) * stride + j] = orig - minCost;
        }
    }

    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        std::vector<double> minv(n + 1, std::numeric_limits<double>::infinity());
        std::vector<char> used(n + 1, 0);
        int j0 = 0;
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = -1;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                double cur = a[size_t(i0) * stride + j] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> sRowToCol(n, -1);
    for (int j = 1; j <= n; ++j) {
        if (p[j] != 0) sRowToCol[p[j] - 1] = j - 1;
    }
    for (int sr = 0; sr < sRows; ++sr) {
        int sc = sRowToCol[sr];
        int r = transposed ? sc : sr;
        int c = transposed ? sr : sc;
        res.rowToCol[r] = c;
        res.colToRow[c] = r;
        res.totalCost += cost[size_t(r) * cols + c];
    }
    return res;
}

// Coupled SwiGLU neuron alignment: applies ONE shared Hungarian neuron
// permutation across gate rows, up rows, and down columns.
inline AlignedExpertWeights alignCoupledSwiGLUNeurons(const std::vector<double>& projGate,
                                                      const std::vector<double>& projUp,
                                                      const std::vector<double>& projDown,
                                                      int srcFfn,
                                                      const std::vector<double>& tgtGate,
                                                      const std::vector<double>& tgtUp,
                                                      const std::vector<double>& tgtDown,
                                                      int tgtFfn, int tgtH) {
    auto projDownT = transposeDense(projDown, tgtH, srcFfn);
    auto tgtDownT = transposeDense(tgtDown, tgtH, tgtFfn);

    std::vector<double> cost(size_t(srcFfn) * tgtFfn, 0.0);
    for (int s = 0; s < srcFfn; ++s) {
        const size_t sOff = size_t(s) * tgtH;
        for (int t = 0; t < tgtFfn; ++t) {
            const size_t tOff = size_t(t) * tgtH;
            double dot = 0.0, nS = 0.0, nT = 0.0;
            for (int j = 0; j < tgtH; ++j) {
                double sg = projGate[sOff + j], su = projUp[sOff + j], sd = projDownT[sOff + j];
                double tg = tgtGate[tOff + j], tu = tgtUp[tOff + j], td = tgtDownT[tOff + j];
                dot += sg * tg + su * tu + sd * td;
                nS += sg * sg + su * su + sd * sd;
                nT += tg * tg + tu * tu + td * td;
            }
            if (nS == 0.0 && nT == 0.0) cost[size_t(s) * tgtFfn + t] = 0.0;
            else if (nS == 0.0 || nT == 0.0) cost[size_t(s) * tgtFfn + t] = 1.0;
            else {
                double c = std::max(-1.0, std::min(1.0, dot / (std::sqrt(nS) * std::sqrt(nT))));
                cost[size_t(s) * tgtFfn + t] = 1.0 - c;
            }
        }
    }

    auto sol = hungarianAssignment(cost, srcFfn, tgtFfn);
    AlignedExpertWeights out;
    out.gate.assign(size_t(tgtFfn) * tgtH, 0.0);
    out.up.assign(size_t(tgtFfn) * tgtH, 0.0);
    out.down.assign(size_t(tgtH) * tgtFfn, 0.0);
    out.hungarianTotalCost = sol.totalCost;

    for (int t = 0; t < tgtFfn; ++t) {
        int s = sol.colToRow[t];
        if (s >= 0) {
            out.matchedNeurons++;
            std::memcpy(out.gate.data() + size_t(t) * tgtH, projGate.data() + size_t(s) * tgtH, sizeof(double) * tgtH);
            std::memcpy(out.up.data() + size_t(t) * tgtH, projUp.data() + size_t(s) * tgtH, sizeof(double) * tgtH);
            for (int h = 0; h < tgtH; ++h) out.down[size_t(h) * tgtFfn + t] = projDown[size_t(h) * srcFfn + s];
        } else {
            // Preserve existing target weights on unmatched slots (zero delta) for parity with TS moeEngine.
            std::memcpy(out.gate.data() + size_t(t) * tgtH, tgtGate.data() + size_t(t) * tgtH, sizeof(double) * tgtH);
            std::memcpy(out.up.data() + size_t(t) * tgtH, tgtUp.data() + size_t(t) * tgtH, sizeof(double) * tgtH);
            for (int h = 0; h < tgtH; ++h) out.down[size_t(h) * tgtFfn + t] = tgtDown[size_t(h) * tgtFfn + t];
        }
    }
    return out;
}

inline PairedCalibration loadPairedCalibrationJson(const QString& path, int expectedDSrc, int expectedDTgt) {
    QFile f(path);
    require(f.open(QIODevice::ReadOnly), "Cannot open paired calibration file: " + path);
    QByteArray raw = f.readAll();
    require(!raw.isEmpty(), "Paired calibration file is empty");
    QJsonParseError err;
    auto doc = QJsonDocument::fromJson(raw, &err);
    require(err.error == QJsonParseError::NoError && doc.isObject(),
            "Invalid paired calibration JSON: " + err.errorString());
    QJsonObject root = doc.object();
    QJsonObject obj = root.contains("pairedActivations") && root["pairedActivations"].isObject()
                          ? root["pairedActivations"].toObject()
                          : root;

    require(obj.contains("sourceSamples") && obj["sourceSamples"].isArray(),
            "Paired calibration JSON missing sourceSamples array");
    require(obj.contains("targetSamples") && obj["targetSamples"].isArray(),
            "Paired calibration JSON missing targetSamples array");

    const QJsonArray srcRows = obj["sourceSamples"].toArray();
    const QJsonArray tgtRows = obj["targetSamples"].toArray();
    require(!srcRows.isEmpty() && srcRows.size() == tgtRows.size(),
            "Paired calibration sourceSamples and targetSamples must be non-empty with equal token counts");

    PairedCalibration cal;
    cal.fileSha256 = sha256Hex(raw);
    cal.tokens = srcRows.size();
    cal.dSrc = expectedDSrc;
    cal.dTgt = expectedDTgt;
    cal.calibrationDataset = obj.value("calibrationDataset").toString();
    cal.sourceCheckpoint = obj.value("sourceCheckpoint").toString();
    cal.targetCheckpoint = obj.value("targetCheckpoint").toString();
    cal.tensorName = obj.value("tensorName").toString();

    cal.srcAct.resize(size_t(cal.tokens) * expectedDSrc);
    cal.tgtAct.resize(size_t(cal.tokens) * expectedDTgt);

    for (int t = 0; t < cal.tokens; ++t) {
        require(srcRows[t].isArray() && tgtRows[t].isArray(), "Paired calibration rows must be arrays");
        const auto sr = srcRows[t].toArray();
        const auto tr = tgtRows[t].toArray();
        require(sr.size() == expectedDSrc,
                QString("Calibration source width (%1) != expected (%2)").arg(sr.size()).arg(expectedDSrc));
        require(tr.size() == expectedDTgt,
                QString("Calibration target width (%1) != expected (%2)").arg(tr.size()).arg(expectedDTgt));
        for (int i = 0; i < expectedDSrc; ++i) {
            require(sr[i].isDouble(), "Calibration source entry must be a finite number");
            double v = sr[i].toDouble();
            require(std::isfinite(v), "Non-finite calibration source activation");
            cal.srcAct[size_t(t) * expectedDSrc + i] = v;
        }
        for (int j = 0; j < expectedDTgt; ++j) {
            require(tr[j].isDouble(), "Calibration target entry must be a finite number");
            double v = tr[j].toDouble();
            require(std::isfinite(v), "Non-finite calibration target activation");
            cal.tgtAct[size_t(t) * expectedDTgt + j] = v;
        }
    }
    return cal;
}

// Writes pure native-format SafeTensors expert weights (exact target shape and
// dtype, zero custom wrapper metadata required at inference time).
inline NativeExportReceipt exportNativeExpertSafeTensors(const QString& destination,
                                                         const std::vector<double>& gate,
                                                         const std::vector<double>& up,
                                                         const std::vector<double>& down,
                                                         int ffnDim, int hiddenDim,
                                                         const QString& dtype) {
    require(destination.endsWith(".safetensors", Qt::CaseInsensitive),
            "Native target expert export must end with .safetensors");
    require(!QFileInfo::exists(destination), "Export destination already exists; refusing to overwrite");
    require(gate.size() == size_t(ffnDim) * hiddenDim &&
                up.size() == size_t(ffnDim) * hiddenDim &&
                down.size() == size_t(hiddenDim) * ffnDim,
            "Native expert export weight buffer size mismatch");

    QByteArray gBytes = encodeFloatBuffer(gate, dtype);
    QByteArray uBytes = encodeFloatBuffer(up, dtype);
    QByteArray dBytes = encodeFloatBuffer(down, dtype);

    U64 o0 = 0;
    U64 o1 = o0 + U64(gBytes.size());
    U64 o2 = o1 + U64(uBytes.size());
    U64 o3 = o2 + U64(dBytes.size());

    QJsonObject header;
    header["gate_proj.weight"] = QJsonObject{
        {"dtype", dtype},
        {"shape", QJsonArray{ffnDim, hiddenDim}},
        {"data_offsets", QJsonArray{double(o0), double(o1)}},
    };
    header["up_proj.weight"] = QJsonObject{
        {"dtype", dtype},
        {"shape", QJsonArray{ffnDim, hiddenDim}},
        {"data_offsets", QJsonArray{double(o1), double(o2)}},
    };
    header["down_proj.weight"] = QJsonObject{
        {"dtype", dtype},
        {"shape", QJsonArray{hiddenDim, ffnDim}},
        {"data_offsets", QJsonArray{double(o2), double(o3)}},
    };

    QByteArray headerBytes = QJsonDocument(header).toJson(QJsonDocument::Compact);
    QByteArray prefix(8, '\0');
    qToLittleEndian<quint64>(quint64(headerBytes.size()), reinterpret_cast<uchar*>(prefix.data()));

    QByteArray fullFile;
    fullFile.reserve(8 + headerBytes.size() + gBytes.size() + uBytes.size() + dBytes.size());
    fullFile.append(prefix);
    fullFile.append(headerBytes);
    fullFile.append(gBytes);
    fullFile.append(uBytes);
    fullFile.append(dBytes);

    QFile out(destination);
    require(out.open(QIODevice::WriteOnly | QIODevice::NewOnly), "Cannot create native target export file: " + destination);
    require(out.write(fullFile) == fullFile.size() && out.flush(), "Failed writing native target export file");
    out.close();

    NativeExportReceipt r;
    r.path = destination;
    r.fileSha256 = sha256Hex(fullFile);
    r.dtype = dtype;
    r.gateSha256 = sha256Hex(gBytes);
    r.upSha256 = sha256Hex(uBytes);
    r.downSha256 = sha256Hex(dBytes);
    r.totalBytes = U64(fullFile.size());
    r.hidden = hiddenDim;
    r.intermediate = ffnDim;
    return r;
}

inline QJsonObject vectorMetrics(const QVector<double>& pred, const QVector<double>& ref) {
    require(pred.size() == ref.size(), "Vector metric width mismatch");
    double ss = 0.0, refSq = 0.0, predSq = 0.0, dot = 0.0, peak = 0.0;
    for (int i = 0; i < pred.size(); ++i) {
        double d = pred[i] - ref[i];
        ss += d * d;
        refSq += ref[i] * ref[i];
        predSq += pred[i] * pred[i];
        dot += pred[i] * ref[i];
        peak = qMax(peak, std::abs(d));
    }
    return {
        {"rms", std::sqrt(ss / std::max(1, pred.size()))},
        {"maxAbs", peak},
        {"relativeL2", refSq > 0.0 ? QJsonValue(std::sqrt(ss / refSq)) : QJsonValue(QJsonValue::Null)},
        {"cosine", (refSq > 0.0 && predSq > 0.0)
                       ? QJsonValue(qBound(-1.0, dot / (std::sqrt(refSq) * std::sqrt(predSq)), 1.0))
                       : QJsonValue(QJsonValue::Null)},
    };
}

inline QVector<double> evalSwiGLU(const std::vector<double>& gate,
                                  const std::vector<double>& up,
                                  const std::vector<double>& down,
                                  int ffnDim, int hiddenDim,
                                  const QVector<double>& x) {
    require(x.size() == hiddenDim, "evalSwiGLU: input width mismatch");
    std::vector<double> z(ffnDim, 0.0);
    for (int i = 0; i < ffnDim; ++i) {
        double a = 0.0, b = 0.0;
        const size_t off = size_t(i) * hiddenDim;
        for (int j = 0; j < hiddenDim; ++j) {
            a += gate[off + j] * x[j];
            b += up[off + j] * x[j];
        }
        double e = std::exp(-std::abs(a));
        z[i] = (a >= 0.0 ? a / (1.0 + e) : a * e / (1.0 + e)) * b;
    }
    QVector<double> y(hiddenDim, 0.0);
    for (int h = 0; h < hiddenDim; ++h) {
        double acc = 0.0;
        const size_t off = size_t(h) * ffnDim;
        for (int i = 0; i < ffnDim; ++i) acc += down[off + i] * z[i];
        require(std::isfinite(acc), "evalSwiGLU: non-finite output");
        y[h] = acc;
    }
    return y;
}

} // namespace calibrated
} // namespace wl

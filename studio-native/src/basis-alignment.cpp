#include "basis-alignment.hpp"
#include <QCryptographicHash>
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace wl {
namespace {

using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

QString sha256Hex(const QByteArray& bytes) {
    return QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
}

void canonicalizeColumns(Eigen::MatrixXd& V) {
    for (Eigen::Index c = 0; c < V.cols(); ++c) {
        Eigen::Index bestIdx = 0;
        double bestAbs = -1.0;
        for (Eigen::Index r = 0; r < V.rows(); ++r) {
            const double a = std::abs(V(r, c));
            if (a > bestAbs) {
                bestAbs = a;
                bestIdx = r;
            }
        }
        if (bestAbs > 0.0 && V(bestIdx, c) < 0.0) {
            V.col(c) = -V.col(c);
        }
    }
}

// Deterministic DCT-II orthonormal basis [rows x cols] (cols <= rows) for
// deterministic subspace iteration without any random number generation.
Eigen::MatrixXd deterministicDctBasis(Eigen::Index rows, Eigen::Index cols) {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    Eigen::MatrixXd B(rows, cols);
    const double invSqrtN = 1.0 / std::sqrt(double(rows));
    const double scale = std::sqrt(2.0 / double(rows));
    for (Eigen::Index j = 0; j < cols; ++j) {
        if (j == 0) {
            B.col(j).setConstant(invSqrtN);
        } else {
            for (Eigen::Index i = 0; i < rows; ++i) {
                B(i, j) = scale * std::cos(kPi * (double(i) + 0.5) * double(j) / double(rows));
            }
        }
    }
    return B;
}

double estimateLargestEigenvalueSym(const Eigen::MatrixXd& G) {
    const Eigen::Index n = G.rows();
    if (n == 0) return 0.0;
    Eigen::VectorXd v(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        v(i) = std::cos(double(i + 1) * 0.37) + 0.5;
    }
    const double initNorm = v.norm();
    if (initNorm == 0.0) return 0.0;
    v /= initNorm;
    double lambdaMax = 0.0;
    for (int iter = 0; iter < 32; ++iter) {
        Eigen::VectorXd w = G * v;
        const double wn = w.norm();
        if (wn <= 0.0 || !std::isfinite(wn)) return 0.0;
        lambdaMax = v.dot(w);
        v = w / wn;
    }
    return std::max(0.0, lambdaMax);
}

struct LowRankFactor {
    RowMatrixXd left;  // [rows x rank]
    RowMatrixXd right; // [cols x rank]
    int rank = 0;
};

// Exact thin SVD of a factored matrix A * B^T where A is [m x r], B is [n x r],
// truncated to at most maxRank singular triplets.
LowRankFactor truncateFactoredProduct(const Eigen::MatrixXd& A,
                                      const Eigen::MatrixXd& B,
                                      int maxRank) {
    const Eigen::Index m = A.rows();
    const Eigen::Index n = B.rows();
    const Eigen::Index r = A.cols();
    require(B.cols() == r && r > 0, "Invalid factored product dimensions");

    Eigen::HouseholderQR<Eigen::MatrixXd> qrA(A);
    Eigen::MatrixXd Q1 = qrA.householderQ() * Eigen::MatrixXd::Identity(m, r);
    Eigen::MatrixXd R1 = qrA.matrixQR().topLeftCorner(r, r).triangularView<Eigen::Upper>();

    Eigen::HouseholderQR<Eigen::MatrixXd> qrB(B);
    Eigen::MatrixXd Q2 = qrB.householderQ() * Eigen::MatrixXd::Identity(n, r);
    Eigen::MatrixXd R2 = qrB.matrixQR().topLeftCorner(r, r).triangularView<Eigen::Upper>();

    Eigen::MatrixXd core = R1 * R2.transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd(core, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& sv = svd.singularValues();

    const int keepLimit = (maxRank > 0) ? std::min<int>(maxRank, int(sv.size())) : int(sv.size());
    const double tol = sv.size() > 0 ? sv(0) * 1e-12 : 0.0;
    int effRank = 0;
    for (int i = 0; i < keepLimit; ++i) {
        if (sv(i) > tol) ++effRank;
    }
    if (effRank == 0 && keepLimit > 0) effRank = 1;

    Eigen::VectorXd sqrtS(effRank);
    for (int i = 0; i < effRank; ++i) {
        sqrtS(i) = std::sqrt(std::max(0.0, sv(i)));
    }

    LowRankFactor out;
    out.rank = effRank;
    out.left = (Q1 * svd.matrixU().leftCols(effRank)) * sqrtS.asDiagonal();
    out.right = (Q2 * svd.matrixV().leftCols(effRank)) * sqrtS.asDiagonal();
    return out;
}

// Compute truncated rank-k SVD of a dense matrix T [m x n] (using exact BDCSVD when
// min(m, n) <= 384, or deterministic block subspace iteration for large matrices).
LowRankFactor truncateDenseMatrix(const RowMatrixXd& T, int maxRank) {
    const Eigen::Index m = T.rows();
    const Eigen::Index n = T.cols();
    const int fullMax = int(std::min(m, n));
    const int targetRank = (maxRank > 0) ? std::min(maxRank, fullMax) : fullMax;
    require(targetRank > 0, "Truncation rank must be positive");

    if (fullMax <= 384) {
        Eigen::MatrixXd Td = T;
        Eigen::BDCSVD<Eigen::MatrixXd> svd(Td, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd& sv = svd.singularValues();
        const double tol = sv.size() > 0 ? sv(0) * 1e-12 : 0.0;
        int effRank = 0;
        for (int i = 0; i < targetRank; ++i) {
            if (sv(i) > tol) ++effRank;
        }
        if (effRank == 0) effRank = 1;
        Eigen::VectorXd sqrtS(effRank);
        for (int i = 0; i < effRank; ++i) sqrtS(i) = std::sqrt(std::max(0.0, sv(i)));
        LowRankFactor out;
        out.rank = effRank;
        out.left = svd.matrixU().leftCols(effRank) * sqrtS.asDiagonal();
        out.right = svd.matrixV().leftCols(effRank) * sqrtS.asDiagonal();
        return out;
    }

    // Deterministic subspace iteration for high-dimensional matrices (e.g. 7168x2048).
    const Eigen::Index oversample = std::min<Eigen::Index>(n, Eigen::Index(targetRank) + 16);
    Eigen::MatrixXd Q = deterministicDctBasis(n, oversample);
    for (int it = 0; it < 4; ++it) {
        Eigen::MatrixXd Y = T * Q;       // [m x oversample]
        Eigen::MatrixXd Z = T.transpose() * Y; // [n x oversample]
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
        Q = qr.householderQ() * Eigen::MatrixXd::Identity(n, oversample);
    }
    Eigen::MatrixXd B = T * Q; // [m x oversample]
    Eigen::BDCSVD<Eigen::MatrixXd> svd(B, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& sv = svd.singularValues();
    const double tol = sv.size() > 0 ? sv(0) * 1e-12 : 0.0;
    int effRank = 0;
    for (int i = 0; i < targetRank && i < int(sv.size()); ++i) {
        if (sv(i) > tol) ++effRank;
    }
    if (effRank == 0) effRank = 1;
    Eigen::VectorXd sqrtS(effRank);
    for (int i = 0; i < effRank; ++i) sqrtS(i) = std::sqrt(std::max(0.0, sv(i)));

    LowRankFactor out;
    out.rank = effRank;
    out.left = svd.matrixU().leftCols(effRank) * sqrtS.asDiagonal();
    out.right = (Q * svd.matrixV().leftCols(effRank)) * sqrtS.asDiagonal();
    return out;
}

// Compute top-k right singular vectors V [d x k] of M [m x d].
Eigen::MatrixXd principalRightSubspace(const RowMatrixXd& M, int k) {
    const Eigen::Index m = M.rows();
    const Eigen::Index d = M.cols();
    require(m > 0 && d > 0 && k > 0 && k <= d, "Invalid SVD subspace geometry");
    const int actualK = std::min<int>(k, int(std::min(m, d)));

    Eigen::MatrixXd V;
    if (std::min(m, d) <= 384) {
        Eigen::MatrixXd Md = M;
        Eigen::BDCSVD<Eigen::MatrixXd> svd(Md, Eigen::ComputeThinV);
        V = svd.matrixV().leftCols(actualK);
    } else {
        const Eigen::Index oversample = std::min<Eigen::Index>(d, Eigen::Index(actualK) + 16);
        Eigen::MatrixXd Q = deterministicDctBasis(d, oversample);
        for (int it = 0; it < 4; ++it) {
            Eigen::MatrixXd Y = M * Q;
            Eigen::MatrixXd Z = M.transpose() * Y;
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
            Q = qr.householderQ() * Eigen::MatrixXd::Identity(d, oversample);
        }
        Eigen::MatrixXd B = M * Q;
        Eigen::BDCSVD<Eigen::MatrixXd> svd(B, Eigen::ComputeThinV);
        V = Q * svd.matrixV().leftCols(actualK);
    }
    canonicalizeColumns(V);
    return V;
}

struct RidgeDirectionResult {
    RowMatrixXd map;     // [dIn x dOut]
    RowMatrixXd left;    // [dIn x rank] when lowRank
    RowMatrixXd right;   // [dOut x rank] when lowRank
    bool lowRank = false;
    int effectiveRank = 0;
    double conditionNumber = 0.0;
    double maxSingularValue = 0.0;
    bool usedDual = false;
};

// Solve T = (X^T X + lambda I)^{-1} X^T Y  in FP64 (or explicitly diagonal-RMS-whitened
// T = D^{-1} (X_w^T X_w + lambda I)^{-1} X_w^T Y where X_w = X D^{-1} when whiten == true).
// X: [N x dIn], Y: [N x dOut] -> T: [dIn x dOut].
RidgeDirectionResult solveRidgeDirection(const RowMatrixXd& X,
                                         const RowMatrixXd& Y,
                                         double lambda,
                                         double maxCond,
                                         int maxRank,
                                         bool whiten) {
    const Eigen::Index N = X.rows();
    const Eigen::Index dIn = X.cols();
    const Eigen::Index dOut = Y.cols();
    require(N > 0 && Y.rows() == N && dIn > 0 && dOut > 0, "Invalid Ridge activation matrix shapes");
    require(dIn <= MAX_ALIGN_DIM && dOut <= MAX_ALIGN_DIM, "Hidden dimension exceeds 8192 alignment limit");
    require(std::isfinite(lambda) && lambda > 0.0, "Ridge regularization lambda must be finite and strictly positive");
    require(std::isfinite(maxCond) && maxCond >= 1.0, "maxConditionNumber must be finite and >= 1");
    require(X.allFinite() && Y.allFinite(), "Non-finite value in calibration activations");

    Eigen::VectorXd invScale;
    RowMatrixXd Xeff;
    const RowMatrixXd* Xptr = &X;
    if (whiten) {
        invScale.resize(dIn);
        const double invN = 1.0 / double(N);
        for (Eigen::Index j = 0; j < dIn; ++j) {
            const double rms = std::sqrt(X.col(j).squaredNorm() * invN);
            require(std::isfinite(rms), "Non-finite channel RMS during activation whitening");
            invScale(j) = (rms > 1e-12) ? (1.0 / rms) : 1.0;
        }
        Xeff = X * invScale.asDiagonal();
        require(Xeff.allFinite(), "Non-finite value in whitened activations");
        Xptr = &Xeff;
    }
    const RowMatrixXd& Xw = *Xptr;

    RidgeDirectionResult out;
    const bool useDual = (N < dIn);
    out.usedDual = useDual;

    if (useDual) {
        // Primal-dual Woodbury identity:
        //   (Xw^T Xw + lambda I)^{-1} Xw^T Y = Xw^T (Xw Xw^T + lambda I_N)^{-1} Y
        Eigen::MatrixXd K = Xw * Xw.transpose(); // [N x N]
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(K, Eigen::EigenvaluesOnly);
        require(es.info() == Eigen::Success, "Eigenvalue computation failed on activation Gram matrix");
        const double maxEig = std::max(0.0, es.eigenvalues()(N - 1));
        const double cond = (maxEig + lambda) / lambda;
        require(std::isfinite(cond) && cond <= maxCond,
                QStringLiteral("Ridge system is ill-conditioned (cond=%1 > max=%2); increase lambda")
                    .arg(cond, 0, 'g', 6)
                    .arg(maxCond, 0, 'g', 6));
        out.conditionNumber = cond;
        out.maxSingularValue = std::sqrt(maxEig);

        K.diagonal().array() += lambda;
        Eigen::LLT<Eigen::MatrixXd> llt(K);
        require(llt.info() == Eigen::Success, "Cholesky factorization failed on regularized dual Gram matrix");
        Eigen::MatrixXd W = llt.solve(Y); // [N x dOut]
        require(W.allFinite(), "Non-finite solution in dual Ridge solve");

        Eigen::MatrixXd unwhitenedXt = whiten
            ? Eigen::MatrixXd(invScale.asDiagonal() * Xw.transpose())
            : Eigen::MatrixXd(Xw.transpose());

        const bool wantTrunc = (maxRank > 0 && maxRank < int(std::min(dIn, dOut)));
        if (wantTrunc) {
            auto fac = truncateFactoredProduct(unwhitenedXt, W.transpose(), maxRank);
            out.lowRank = true;
            out.effectiveRank = fac.rank;
            out.left = std::move(fac.left);
            out.right = std::move(fac.right);
            out.map = out.left * out.right.transpose();
        } else {
            out.map = unwhitenedXt * W;
            out.effectiveRank = int(std::min({N, dIn, dOut}));
        }
    } else {
        // Primal normal equations:
        //   (Xw^T Xw + lambda I) Tw = Xw^T Y
        Eigen::MatrixXd G = Xw.transpose() * Xw; // [dIn x dIn]
        double maxEig = 0.0;
        double minEig = 0.0;
        if (dIn <= 1024) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G, Eigen::EigenvaluesOnly);
            require(es.info() == Eigen::Success, "Eigenvalue computation failed on primal Gram matrix");
            minEig = std::max(0.0, es.eigenvalues()(0));
            maxEig = std::max(0.0, es.eigenvalues()(dIn - 1));
        } else {
            maxEig = estimateLargestEigenvalueSym(G);
            minEig = 0.0;
        }
        const double cond = (maxEig + lambda) / (minEig + lambda);
        require(std::isfinite(cond) && cond <= maxCond,
                QStringLiteral("Ridge system is ill-conditioned (cond=%1 > max=%2); increase lambda")
                    .arg(cond, 0, 'g', 6)
                    .arg(maxCond, 0, 'g', 6));
        out.conditionNumber = cond;
        out.maxSingularValue = std::sqrt(maxEig);

        G.diagonal().array() += lambda;
        Eigen::LLT<Eigen::MatrixXd> llt(G);
        require(llt.info() == Eigen::Success, "Cholesky factorization failed on regularized primal Gram matrix");
        Eigen::MatrixXd rhs = Xw.transpose() * Y;
        Eigen::MatrixXd Tw = llt.solve(rhs);
        require(Tw.allFinite(), "Non-finite solution in primal Ridge solve");

        out.map = whiten ? RowMatrixXd(invScale.asDiagonal() * Tw) : RowMatrixXd(Tw);
        if (maxRank > 0 && maxRank < int(std::min(dIn, dOut))) {
            auto fac = truncateDenseMatrix(out.map, maxRank);
            out.lowRank = true;
            out.effectiveRank = fac.rank;
            out.left = std::move(fac.left);
            out.right = std::move(fac.right);
            out.map = out.left * out.right.transpose();
        } else {
            out.effectiveRank = int(std::min(dIn, dOut));
        }
    }

    require(out.map.allFinite(), "Fitted Ridge transport operator contains non-finite values");
    return out;
}

QByteArray encodeMatrixLittleEndian(const RowMatrixXd& M, const QString& dtype) {
    const Eigen::Index count = M.size();
    if (dtype == QStringLiteral("F64")) {
        QByteArray buf(int(count * 8), Qt::Uninitialized);
        auto* dst = reinterpret_cast<uchar*>(buf.data());
        const double* src = M.data();
        for (Eigen::Index i = 0; i < count; ++i) {
            quint64 bits = 0;
            std::memcpy(&bits, &src[i], sizeof(bits));
            qToLittleEndian<quint64>(bits, dst + i * 8);
        }
        return buf;
    }
    // Default F32
    QByteArray buf(int(count * 4), Qt::Uninitialized);
    auto* dst = reinterpret_cast<uchar*>(buf.data());
    const double* src = M.data();
    for (Eigen::Index i = 0; i < count; ++i) {
        const float f = float(src[i]);
        require(std::isfinite(f), "Matrix coefficient overflowed F32 during artifact serialization");
        quint32 bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        qToLittleEndian<quint32>(bits, dst + i * 4);
    }
    return buf;
}

RowMatrixXd stackExpertHiddenRows(const SwiGLUWeights& w) {
    require(w.hidden > 0 && w.intermediate > 0 && w.hidden <= MAX_ALIGN_DIM && w.intermediate <= MAX_ALIGN_DIM,
            "Expert dimensions outside [1, 8192]");
    require(w.gate.rows() == w.intermediate && w.gate.cols() == w.hidden &&
            w.up.rows() == w.intermediate && w.up.cols() == w.hidden &&
            w.down.rows() == w.hidden && w.down.cols() == w.intermediate,
            "Expert weight matrix shape mismatch");
    require(w.gate.allFinite() && w.up.allFinite() && w.down.allFinite(),
            "Expert weights contain non-finite values");

    RowMatrixXd M(3 * w.intermediate, w.hidden);
    M.topRows(w.intermediate) = w.gate;
    M.middleRows(w.intermediate, w.intermediate) = w.up;
    M.bottomRows(w.intermediate) = w.down.transpose();
    return M;
}

QVector<QVector<double>> buildCoupledNeuronSignatures(const SwiGLUWeights& w) {
    QVector<QVector<double>> sigs;
    sigs.reserve(w.intermediate);
    const int H = w.hidden;
    for (int k = 0; k < w.intermediate; ++k) {
        QVector<double> v(3 * H);
        for (int h = 0; h < H; ++h) {
            v[h] = w.gate(k, h);
            v[H + h] = w.up(k, h);
            v[2 * H + h] = w.down(h, k);
        }
        sigs.push_back(std::move(v));
    }
    return sigs;
}

} // namespace

BasisAlignmentOperator fitWhitenedRidgeAlignment(
    const RowMatrixXd& hSrc,
    const RowMatrixXd& hTgt,
    const AlignmentOptions& opts,
    const QString& srcActSha,
    const QString& tgtActSha) {

    const Eigen::Index N = hSrc.rows();
    const Eigen::Index dSrc = hSrc.cols();
    const Eigen::Index dTgt = hTgt.cols();
    require(N > 0 && hTgt.rows() == N, "Source and target activations must have equal non-zero sample count");
    require(dSrc > 0 && dSrc <= MAX_ALIGN_DIM && dTgt > 0 && dTgt <= MAX_ALIGN_DIM,
            "Activation hidden dimensions outside [1, 8192]");

    // Output map: T_out = (H_src^T H_src + lambda I)^{-1} H_src^T H_tgt  [dSrc x dTgt]
    // (or explicitly diagonal-RMS-whitened when opts.whiten == true)
    auto outSol = solveRidgeDirection(hSrc, hTgt, opts.lambda, opts.maxConditionNumber, opts.maxRank, opts.whiten);

    // Input map: T_in = (H_tgt^T H_tgt + lambda I)^{-1} H_tgt^T H_src    [dTgt x dSrc]
    // Stored as P = T_in^T [dSrc x dTgt] so alignedGate = srcGate * P and alignedUp = srcUp * P.
    auto inSol = solveRidgeDirection(hTgt, hSrc, opts.lambda, opts.maxConditionNumber, opts.maxRank, opts.whiten);

    BasisAlignmentOperator op;
    op.mode = AlignmentMode::WhitenedRidge;
    op.srcHidden = int(dSrc);
    op.tgtHidden = int(dTgt);
    op.calibrated = true;
    op.basisCorrespondence = opts.whiten
        ? QStringLiteral("verified-whitened-ridge")
        : QStringLiteral("verified-tikhonov-ridge");
    op.outputMap = std::move(outSol.map);
    op.inputMap = inSol.map.transpose();

    if (outSol.lowRank && inSol.lowRank) {
        op.lowRankStored = true;
        op.rank = std::min(outSol.effectiveRank, inSol.effectiveRank);
        op.outputLeft = std::move(outSol.left);
        op.outputRight = std::move(outSol.right);
        // Since inputMap = T_in^T = (inLeft * inRight^T)^T = inRight * inLeft^T:
        op.inputLeft = std::move(inSol.right);
        op.inputRight = std::move(inSol.left);
    } else {
        op.lowRankStored = false;
        op.rank = std::min(outSol.effectiveRank, inSol.effectiveRank);
    }

    op.ridge.lambda = opts.lambda;
    op.ridge.outputConditionNumber = outSol.conditionNumber;
    op.ridge.inputConditionNumber = inSol.conditionNumber;
    op.ridge.outputMaxSingularValue = outSol.maxSingularValue;
    op.ridge.inputMaxSingularValue = inSol.maxSingularValue;
    op.ridge.sampleCount = int(N);
    op.ridge.effectiveRank = op.rank;
    op.ridge.usedDualSolver = outSol.usedDual || inSol.usedDual;
    op.ridge.whitened = opts.whiten;
    op.ridge.whiteningMethod = opts.whiten ? QStringLiteral("diagonal_rms") : QStringLiteral("none");
    op.ridge.srcActivationsSHA256 = srcActSha;
    op.ridge.tgtActivationsSHA256 = tgtActSha;
    return op;
}

BasisAlignmentOperator fitWeightSpaceSvdAlignment(
    const SwiGLUWeights& src,
    const SwiGLUWeights& tgt,
    const AlignmentOptions& opts) {

    const RowMatrixXd mSrc = stackExpertHiddenRows(src);
    const RowMatrixXd mTgt = stackExpertHiddenRows(tgt);

    const int maxPossibleRank = std::min({src.hidden, tgt.hidden, 3 * src.intermediate, 3 * tgt.intermediate});
    const int requestedRank = (opts.maxRank > 0)
        ? std::min(opts.maxRank, maxPossibleRank)
        : std::min(maxPossibleRank, 256);
    require(requestedRank > 0, "Weight-space SVD rank must be positive");

    const Eigen::MatrixXd vSrc = principalRightSubspace(mSrc, requestedRank); // [srcH x k]
    const Eigen::MatrixXd vTgt = principalRightSubspace(mTgt, requestedRank); // [tgtH x k]
    const int k = int(std::min(vSrc.cols(), vTgt.cols()));
    require(k > 0, "Weight-space SVD produced zero subspace rank");

    BasisAlignmentOperator op;
    op.mode = AlignmentMode::WeightSpaceSvd;
    op.srcHidden = src.hidden;
    op.tgtHidden = tgt.hidden;
    op.rank = k;
    op.calibrated = false;
    op.basisCorrespondence = QStringLiteral("weight-space-only (uncalibrated basis rotation ambiguity)");

    op.inputLeft = vSrc.leftCols(k);
    op.inputRight = vTgt.leftCols(k);
    op.outputLeft = op.inputLeft;
    op.outputRight = op.inputRight;
    op.lowRankStored = (k < std::min(src.hidden, tgt.hidden));
    op.inputMap = op.inputLeft * op.inputRight.transpose();
    op.outputMap = op.inputMap;
    return op;
}

AlignedExpertResult applyAlignmentAndMatchNeurons(
    const SwiGLUWeights& src,
    const SwiGLUWeights& tgt,
    const BasisAlignmentOperator& op,
    int maxExactHungarian) {

    require(src.hidden == op.srcHidden && tgt.hidden == op.tgtHidden,
            "Alignment operator hidden dimensions do not match source/target experts");
    require(src.gate.allFinite() && src.up.allFinite() && src.down.allFinite(),
            "Source expert weights contain non-finite values");
    require(tgt.gate.allFinite() && tgt.up.allFinite() && tgt.down.allFinite(),
            "Target expert weights contain non-finite values");

    // Project source weights into target hidden basis [srcF x tgtH] and [tgtH x srcF].
    SwiGLUWeights proj;
    proj.hidden = op.tgtHidden;
    proj.intermediate = src.intermediate;
    if (op.lowRankStored && op.inputLeft.size() > 0 && op.outputLeft.size() > 0) {
        proj.gate = (src.gate * op.inputLeft) * op.inputRight.transpose();
        proj.up = (src.up * op.inputLeft) * op.inputRight.transpose();
        proj.down = op.outputRight * (op.outputLeft.transpose() * src.down);
    } else {
        proj.gate = src.gate * op.inputMap;
        proj.up = src.up * op.inputMap;
        proj.down = op.outputMap.transpose() * src.down;
    }
    require(proj.gate.allFinite() && proj.up.allFinite() && proj.down.allFinite(),
            "Projected source expert contains non-finite values");

    // Coupled SwiGLU Hungarian neuron matching between projected source neurons and target neurons.
    const auto srcSigs = buildCoupledNeuronSignatures(proj);
    const auto tgtSigs = buildCoupledNeuronSignatures(tgt);
    const auto match = matchExpertsBySignature(srcSigs, tgtSigs, maxExactHungarian);

    QVector<int> neuronMap(tgt.intermediate, -1);
    for (const auto& pair : match.pairs) {
        if (pair.b >= 0 && pair.b < tgt.intermediate) {
            neuronMap[pair.b] = pair.a;
        }
    }

    AlignedExpertResult result;
    result.srcIntermediate = src.intermediate;
    result.neuronMap = neuronMap;
    result.matchingMethod = match.method;
    result.matchingTotalCost = match.totalCost;
    result.matchedNeurons = match.pairs.size();

    result.aligned.hidden = tgt.hidden;
    result.aligned.intermediate = tgt.intermediate;
    result.aligned.gate = RowMatrixXd::Zero(tgt.intermediate, tgt.hidden);
    result.aligned.up = RowMatrixXd::Zero(tgt.intermediate, tgt.hidden);
    result.aligned.down = RowMatrixXd::Zero(tgt.hidden, tgt.intermediate);

    for (int k = 0; k < tgt.intermediate; ++k) {
        const int sk = neuronMap[k];
        if (sk < 0) continue;
        result.aligned.gate.row(k) = proj.gate.row(sk);
        result.aligned.up.row(k) = proj.up.row(sk);
        result.aligned.down.col(k) = proj.down.col(sk);
    }

    return result;
}

Eigen::VectorXd swiGLUForward(const SwiGLUWeights& w, const Eigen::VectorXd& x) {
    require(x.size() == w.hidden, "Probe input width does not match expert hidden dimension");
    Eigen::VectorXd g = w.gate * x;
    Eigen::VectorXd u = w.up * x;
    for (Eigen::Index i = 0; i < g.size(); ++i) {
        const double a = g(i);
        const double e = std::exp(-std::abs(a));
        const double silu = (a >= 0.0) ? (a / (1.0 + e)) : (a * e / (1.0 + e));
        g(i) = silu * u(i);
    }
    Eigen::VectorXd y = w.down * g;
    require(y.allFinite(), "Non-finite SwiGLU forward response");
    return y;
}

SwiGLUWeights unalignedPrefixSliceExpert(const SwiGLUWeights& src, int tgtHidden, int tgtIntermediate) {
    require(tgtHidden > 0 && tgtIntermediate > 0, "Invalid target dimensions for baseline slice");
    SwiGLUWeights out;
    out.hidden = tgtHidden;
    out.intermediate = tgtIntermediate;
    out.gate = RowMatrixXd::Zero(tgtIntermediate, tgtHidden);
    out.up = RowMatrixXd::Zero(tgtIntermediate, tgtHidden);
    out.down = RowMatrixXd::Zero(tgtHidden, tgtIntermediate);
    const int keepH = std::min(src.hidden, tgtHidden);
    const int keepF = std::min(src.intermediate, tgtIntermediate);
    out.gate.topLeftCorner(keepF, keepH) = src.gate.topLeftCorner(keepF, keepH);
    out.up.topLeftCorner(keepF, keepH) = src.up.topLeftCorner(keepF, keepH);
    out.down.topLeftCorner(keepH, keepF) = src.down.topLeftCorner(keepH, keepF);
    return out;
}

ProbeComparisonMetrics evaluateAlignmentProbes(
    const SwiGLUWeights& aligned,
    const SwiGLUWeights& baseline,
    const SwiGLUWeights& target,
    const QVector<Eigen::VectorXd>& probes) {

    ProbeComparisonMetrics m;
    m.probeCount = probes.size();
    if (probes.isEmpty()) return m;

    double alignedErrSq = 0.0, baseErrSq = 0.0, refSq = 0.0;
    double alignedCosSum = 0.0, baseCosSum = 0.0;
    int validCosCount = 0;

    for (const auto& x : probes) {
        const Eigen::VectorXd yTgt = swiGLUForward(target, x);
        const Eigen::VectorXd yAligned = swiGLUForward(aligned, x);
        const Eigen::VectorXd yBase = swiGLUForward(baseline, x);

        alignedErrSq += (yAligned - yTgt).squaredNorm();
        baseErrSq += (yBase - yTgt).squaredNorm();
        refSq += yTgt.squaredNorm();

        const double nTgt = yTgt.norm();
        const double nAl = yAligned.norm();
        const double nBa = yBase.norm();
        if (nTgt > 0.0) {
            alignedCosSum += (nAl > 0.0) ? std::clamp(yAligned.dot(yTgt) / (nAl * nTgt), -1.0, 1.0) : 0.0;
            baseCosSum += (nBa > 0.0) ? std::clamp(yBase.dot(yTgt) / (nBa * nTgt), -1.0, 1.0) : 0.0;
            ++validCosCount;
        }
    }

    m.alignedRelativeL2 = (refSq > 0.0) ? std::sqrt(alignedErrSq / refSq) : 0.0;
    m.baselineRelativeL2 = (refSq > 0.0) ? std::sqrt(baseErrSq / refSq) : 0.0;
    m.alignedCosine = (validCosCount > 0) ? (alignedCosSum / double(validCosCount)) : 0.0;
    m.baselineCosine = (validCosCount > 0) ? (baseCosSum / double(validCosCount)) : 0.0;
    m.relativeL2Reduction = m.baselineRelativeL2 - m.alignedRelativeL2;
    return m;
}

QJsonObject buildBasisAlignmentArtifact(
    const BasisAlignmentOperator& op,
    const AlignedExpertResult& aligned,
    const AlignmentOptions& opts,
    const ProbeComparisonMetrics* metrics,
    const QJsonObject& exportedTarget) {

    const QString dtype = (opts.artifactMatrixDtype == QStringLiteral("F64"))
        ? QStringLiteral("F64") : QStringLiteral("F32");

    QJsonArray neuronMapArr;
    for (int idx : aligned.neuronMap) neuronMapArr.append(idx);

    QJsonObject operators;
    QString representation;
    if (op.lowRankStored && op.inputLeft.size() > 0 && op.outputLeft.size() > 0) {
        representation = QStringLiteral("low_rank");
        const QByteArray inL = encodeMatrixLittleEndian(op.inputLeft, dtype);
        const QByteArray inR = encodeMatrixLittleEndian(op.inputRight, dtype);
        const QByteArray outL = encodeMatrixLittleEndian(op.outputLeft, dtype);
        const QByteArray outR = encodeMatrixLittleEndian(op.outputRight, dtype);
        operators = QJsonObject{
            {QStringLiteral("inputLeftB64"), QString::fromLatin1(inL.toBase64())},
            {QStringLiteral("inputRightB64"), QString::fromLatin1(inR.toBase64())},
            {QStringLiteral("outputLeftB64"), QString::fromLatin1(outL.toBase64())},
            {QStringLiteral("outputRightB64"), QString::fromLatin1(outR.toBase64())},
            {QStringLiteral("inputLeftSHA256"), sha256Hex(inL)},
            {QStringLiteral("inputRightSHA256"), sha256Hex(inR)},
            {QStringLiteral("outputLeftSHA256"), sha256Hex(outL)},
            {QStringLiteral("outputRightSHA256"), sha256Hex(outR)}
        };
    } else {
        representation = QStringLiteral("dense");
        const QByteArray inB = encodeMatrixLittleEndian(op.inputMap, dtype);
        const QByteArray outB = encodeMatrixLittleEndian(op.outputMap, dtype);
        operators = QJsonObject{
            {QStringLiteral("inputMapB64"), QString::fromLatin1(inB.toBase64())},
            {QStringLiteral("outputMapB64"), QString::fromLatin1(outB.toBase64())},
            {QStringLiteral("inputMapSHA256"), sha256Hex(inB)},
            {QStringLiteral("outputMapSHA256"), sha256Hex(outB)}
        };
    }

    QJsonObject artifact{
        {QStringLiteral("schema"), QStringLiteral("weightlab.basis-alignment/1")},
        {QStringLiteral("mode"), op.mode == AlignmentMode::WhitenedRidge
            ? QStringLiteral("whitened_ridge")
            : QStringLiteral("weight_space_svd")},
        {QStringLiteral("basisCorrespondence"), op.basisCorrespondence},
        {QStringLiteral("calibrated"), op.calibrated},
        {QStringLiteral("srcHidden"), op.srcHidden},
        {QStringLiteral("tgtHidden"), op.tgtHidden},
        {QStringLiteral("srcIntermediate"), aligned.srcIntermediate},
        {QStringLiteral("tgtIntermediate"), aligned.aligned.intermediate},
        {QStringLiteral("representation"), representation},
        {QStringLiteral("rank"), op.rank},
        {QStringLiteral("matrixDtype"), dtype},
        {QStringLiteral("neuronMap"), neuronMapArr},
        {QStringLiteral("neuronMatching"), QJsonObject{
            {QStringLiteral("method"), aligned.matchingMethod},
            {QStringLiteral("totalCost"), aligned.matchingTotalCost},
            {QStringLiteral("matchedCount"), aligned.matchedNeurons}
        }},
        {QStringLiteral("operators"), operators},
        {QStringLiteral("training"), false},
        {QStringLiteral("runtimeWrapperRequired"), false}
    };

    if (op.mode == AlignmentMode::WhitenedRidge) {
        artifact[QStringLiteral("ridge")] = QJsonObject{
            {QStringLiteral("lambda"), op.ridge.lambda},
            {QStringLiteral("inputConditionNumber"), op.ridge.inputConditionNumber},
            {QStringLiteral("outputConditionNumber"), op.ridge.outputConditionNumber},
            {QStringLiteral("inputMaxSingularValue"), op.ridge.inputMaxSingularValue},
            {QStringLiteral("outputMaxSingularValue"), op.ridge.outputMaxSingularValue},
            {QStringLiteral("sampleCount"), op.ridge.sampleCount},
            {QStringLiteral("effectiveRank"), op.ridge.effectiveRank},
            {QStringLiteral("usedDualSolver"), op.ridge.usedDualSolver},
            {QStringLiteral("whitened"), op.ridge.whitened},
            {QStringLiteral("whiteningMethod"), op.ridge.whiteningMethod},
            {QStringLiteral("srcActivationsSHA256"), op.ridge.srcActivationsSHA256},
            {QStringLiteral("tgtActivationsSHA256"), op.ridge.tgtActivationsSHA256}
        };
    }

    if (metrics && metrics->probeCount > 0) {
        artifact[QStringLiteral("verification")] = QJsonObject{
            {QStringLiteral("probeCount"), metrics->probeCount},
            {QStringLiteral("alignedRelativeL2"), metrics->alignedRelativeL2},
            {QStringLiteral("baselineRelativeL2"), metrics->baselineRelativeL2},
            {QStringLiteral("alignedCosine"), metrics->alignedCosine},
            {QStringLiteral("baselineCosine"), metrics->baselineCosine},
            {QStringLiteral("relativeL2Reduction"), metrics->relativeL2Reduction}
        };
    }

    if (!exportedTarget.isEmpty()) {
        artifact[QStringLiteral("exportedTarget")] = exportedTarget;
    }

    return artifact;
}

} // namespace wl

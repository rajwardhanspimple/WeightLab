#pragma once
#include "core.hpp"
#include "expert-matching.hpp"
#include <Eigen/Dense>

namespace wl {

constexpr int MAX_ALIGN_DIM = 8192;

enum class AlignmentMode {
    WhitenedRidge,
    WeightSpaceSvd
};

struct AlignmentOptions {
    AlignmentMode mode = AlignmentMode::WhitenedRidge;
    double lambda = 1e-2;
    double maxConditionNumber = 1e12;
    int maxRank = 0; // 0 = full rank (up to min(srcHidden, tgtHidden))
    bool whiten = true;
    int maxExactHungarian = 1024;
    QString artifactMatrixDtype = QStringLiteral("F32"); // "F32" or "F64"
};

struct RidgeDiagnostics {
    double lambda = 0.0;
    double inputConditionNumber = 0.0;
    double outputConditionNumber = 0.0;
    double inputMaxSingularValue = 0.0;
    double outputMaxSingularValue = 0.0;
    int sampleCount = 0;
    int effectiveRank = 0;
    int outputEffectiveRank = 0;
    int inputEffectiveRank = 0;
    bool rankIsLowerBound = false;
    int rankProbeCap = 0;
    bool usedDualSolver = false;
    bool whitened = false;
    QString whiteningMethod;
    QString srcActivationsSHA256;
    QString tgtActivationsSHA256;
};

struct DenseRankMeasurement {
    int effectiveRank = 0;
    bool isLowerBound = false;
    int probeCap = 0;
};

struct SwiGLUWeights {
    int hidden = 0;
    int intermediate = 0;
    // Row-major: gate [intermediate x hidden], up [intermediate x hidden], down [hidden x intermediate]
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> gate;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> up;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> down;
};

struct BasisAlignmentOperator {
    AlignmentMode mode = AlignmentMode::WhitenedRidge;
    int srcHidden = 0;
    int tgtHidden = 0;
    int rank = 0;
    int outputRank = 0;
    int inputRank = 0;
    bool calibrated = false;
    bool lowRankStored = false;
    QString basisCorrespondence;

    // Dense maps [srcHidden x tgtHidden]:
    //   alignedGate = srcGate * inputMap
    //   alignedUp   = srcUp   * inputMap
    //   alignedDown = outputMap.transpose() * srcDown
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> inputMap;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> outputMap;

    // Optional low-rank factors when lowRankStored == true:
    //   inputMap  = inputLeft  * inputRight.transpose()   ([srcHidden x inputRank] * [inputRank x tgtHidden])
    //   outputMap = outputLeft * outputRight.transpose()  ([srcHidden x outputRank] * [outputRank x tgtHidden])
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> inputLeft;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> inputRight;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> outputLeft;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> outputRight;

    RidgeDiagnostics ridge;
};

struct AlignedExpertResult {
    SwiGLUWeights aligned;
    int srcIntermediate = 0;
    QVector<int> neuronMap; // length tgtIntermediate; -1 if zero-padded
    QString matchingMethod;
    double matchingTotalCost = 0.0;
    int matchedNeurons = 0;
};

struct ProbeComparisonMetrics {
    int probeCount = 0;
    double alignedRelativeL2 = 0.0;
    double baselineRelativeL2 = 0.0;
    double alignedCosine = 0.0;
    double baselineCosine = 0.0;
    double relativeL2Reduction = 0.0;
};

// Fit regularized whitened Ridge transport from real paired calibration activations:
//   H_src: [N x srcHidden], H_tgt: [N x tgtHidden]
// Computes:
//   outputMap = (H_src^T H_src + lambda I)^{-1} H_src^T H_tgt   [srcHidden x tgtHidden]
//   inputMap  = ((H_tgt^T H_tgt + lambda I)^{-1} H_tgt^T H_src)^T [srcHidden x tgtHidden]
// Fails closed on invalid lambda, non-finite inputs, or ill-conditioned systems.
BasisAlignmentOperator fitWhitenedRidgeAlignment(
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& hSrc,
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& hTgt,
    const AlignmentOptions& opts,
    const QString& srcActSha = QString(),
    const QString& tgtActSha = QString());

// Fit weight-space SVD principal subspace alignment when paired activations are unavailable.
// Explicitly marks basisCorrespondence as weight-space-only (uncalibrated).
BasisAlignmentOperator fitWeightSpaceSvdAlignment(
    const SwiGLUWeights& src,
    const SwiGLUWeights& tgt,
    const AlignmentOptions& opts);

// Apply fitted hidden-basis operator to source SwiGLU weights and solve coupled
// SwiGLU Hungarian neuron assignment against the target reference expert.
AlignedExpertResult applyAlignmentAndMatchNeurons(
    const SwiGLUWeights& src,
    const SwiGLUWeights& tgt,
    const BasisAlignmentOperator& op,
    int maxExactHungarian = 1024);

// FP64 SwiGLU forward pass: y = down * (silu(gate * x) .* (up * x))
Eigen::VectorXd swiGLUForward(const SwiGLUWeights& w, const Eigen::VectorXd& x);

// Unaligned coordinate-slicing baseline (prefix slice) for error comparison.
SwiGLUWeights unalignedPrefixSliceExpert(const SwiGLUWeights& src, int tgtHidden, int tgtIntermediate);

// Evaluate FP64 probe relative L2 and cosine similarity vs target reference expert
// and vs unaligned coordinate-slicing baseline.
ProbeComparisonMetrics evaluateAlignmentProbes(
    const SwiGLUWeights& aligned,
    const SwiGLUWeights& baseline,
    const SwiGLUWeights& target,
    const QVector<Eigen::VectorXd>& probes);

// Measure numerical rank of a dense matrix M, disclosing lower-bound probe cap when min(m,n) > 1024.
DenseRankMeasurement measureDenseNumericalRank(
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& M);

// Serialize versioned compact projection artifact (schema "weightlab.basis-alignment/1").
QJsonObject buildBasisAlignmentArtifact(
    const BasisAlignmentOperator& op,
    const AlignedExpertResult& aligned,
    const AlignmentOptions& opts,
    const ProbeComparisonMetrics* metrics = nullptr,
    const QJsonObject& exportedTarget = QJsonObject());

} // namespace wl

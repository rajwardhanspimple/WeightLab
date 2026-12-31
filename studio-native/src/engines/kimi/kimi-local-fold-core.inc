// Finite-domain local SwiGLU folding with empirical post-aggregate RMSNorm calibration.
// Fits a single-slot native bias-free SwiGLU operator (gate_up_proj, down_proj) in target
// geometry over authentic target checkpoint activations, verifies bounded-domain fidelity on
// held-out activations, and stages only native tensor slices with exact byte-range isolation.
// Does NOT claim global real-arithmetic equivalence (excluded by proveKimiSwiGLURay).
namespace {

struct AuthenticActivations {
    QString datasetName, datasetSHA256, checkpointSHA256, fileSHA256;
    QString captureSource;      // "target-layer-forward" (staging-eligible) | "token-embedding-proxy" (audit-only)
    QString captureHook;        // target-layer MLP input hook identifier (required for target-layer-forward)
    bool precedingTransformerExecuted = false;
    bool independentHeldOutDeclared = false;
    bool calibrationHeldOutDisjoint = false;
    int overlapCount = 0;
    int layer = -1, hidden = 0;
    QVector<QVector<double>> calibration, heldOut;
};

struct TargetSlotLayout {
    bool valid = false;
    QString error;
    QString layoutKind; // "packed-gate-up" | "stacked-split" | "split"
    QString dtype;      // "BF16" | "F16" | "F32"
    int layer = -1, slot = -1, expertCount = 0, hidden = 0, intermediate = 0;
    struct Slice {
        QString role;       // "gate_up_proj" | "gate_proj" | "up_proj" | "down_proj"
        QString tensorName;
        QVector<U64> shape;
        U64 offset = 0, bytes = 0;
    };
    QVector<Slice> slices;
};

double vecNorm2(const QVector<double>& v) {
    double s = 0.;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

QByteArray encodeScalarVector(const QVector<double>& values, const QString& dtype,
                              double& maxAbsErr, double& relWeightErr, U64& roundedCount, bool& overflow) {
    const int unit = safeType(dtype).unit;
    QByteArray out(values.size() * unit, Qt::Uninitialized);
    auto* w = reinterpret_cast<uchar*>(out.data());
    double sumSq = 0., errSq = 0.;
    maxAbsErr = 0.;
    roundedCount = 0;
    overflow = false;
    for (int i = 0; i < values.size(); ++i) {
        const double x = values[i];
        if (!std::isfinite(x)) { overflow = true; return {}; }
        const float f = float(x);
        quint32 bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        if (dtype == "F32") qToLittleEndian<quint32>(bits, w + i * unit);
        else if (dtype == "BF16") qToLittleEndian<quint16>(bfloatWord(bits), w + i * unit);
        else if (dtype == "F16") qToLittleEndian<quint16>(halfWord(bits), w + i * unit);
        else require(false, "Unsupported native target dtype: " + dtype);
        const double y = decode(w + i * unit, dtype);
        if (!std::isfinite(y)) { overflow = true; return {}; }
        const double e = std::abs(y - x);
        maxAbsErr = qMax(maxAbsErr, e);
        if (e != 0.) ++roundedCount;
        sumSq += x * x;
        errSq += e * e;
    }
    relWeightErr = sumSq > 0. ? std::sqrt(errSq / sumSq) : 0.;
    return out;
}

QVector<double> decodeScalarBytes(const QByteArray& bytes, const QString& dtype) {
    const int unit = safeType(dtype).unit;
    require(bytes.size() % unit == 0, "Unaligned native tensor bytes");
    const int n = bytes.size() / unit;
    QVector<double> out(n);
    const auto* p = reinterpret_cast<const uchar*>(bytes.constData());
    for (int i = 0; i < n; ++i) {
        out[i] = decode(p + i * unit, dtype);
        require(std::isfinite(out[i]), "Non-finite native weight");
    }
    return out;
}

// Deterministic symmetric Jacobi eigendecomposition for an n x n symmetric matrix A.
// Returns eigenvalues descending and columns of V as corresponding orthonormal eigenvectors.
void jacobiEigenSymmetric(int n, QVector<double> A, QVector<double>& evals, QVector<double>& V, int maxSweeps = 32) {
    V.fill(0., n * n);
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.;
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        double offMax = 0.;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                offMax = qMax(offMax, std::abs(apq));
                if (std::abs(apq) <= 1e-13) continue;
                const double app = A[p * n + p], aqq = A[q * n + q];
                const double tau = (aqq - app) / (2. * apq);
                const double t = (tau >= 0. ? 1. : -1.) / (std::abs(tau) + std::sqrt(1. + tau * tau));
                const double c = 1. / std::sqrt(1. + t * t);
                const double s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    const double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (offMax <= 1e-12) break;
    }
    QVector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return A[a * n + a] > A[b * n + b]; });
    evals.resize(n);
    QVector<double> Vsorted(n * n);
    for (int k = 0; k < n; ++k) {
        const int idx = order[k];
        evals[k] = A[idx * n + idx];
        for (int r = 0; r < n; ++r) Vsorted[r * n + k] = V[r * n + idx];
    }
    V = std::move(Vsorted);
}

// Cholesky solver for SPD system G * X = B where G is F x F (row-major) and B is F x H (row-major).
// Solves in-place into X (F x H).
bool solveCholeskySPD(int F, int H, const QVector<double>& G, const QVector<double>& B, QVector<double>& X) {
    QVector<double> L(F * F, 0.);
    for (int i = 0; i < F; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = G[i * F + j];
            for (int k = 0; k < j; ++k) s -= L[i * F + k] * L[j * F + k];
            if (i == j) {
                if (!(s > 0.) || !std::isfinite(s)) return false;
                L[i * F + j] = std::sqrt(s);
            } else {
                L[i * F + j] = s / L[j * F + j];
            }
        }
    }
    // Forward substitution: L * Z = B
    QVector<double> Z(F * H, 0.);
    for (int i = 0; i < F; ++i) {
        const double diag = L[i * F + i];
        for (int h = 0; h < H; ++h) {
            double s = B[i * H + h];
            for (int k = 0; k < i; ++k) s -= L[i * F + k] * Z[k * H + h];
            Z[i * H + h] = s / diag;
        }
    }
    // Backward substitution: L^T * X = Z
    X.resize(F * H);
    for (int i = F - 1; i >= 0; --i) {
        const double diag = L[i * F + i];
        for (int h = 0; h < H; ++h) {
            double s = Z[i * H + h];
            for (int k = i + 1; k < F; ++k) s -= L[k * F + i] * X[k * H + h];
            X[i * H + h] = s / diag;
        }
    }
    return true;
}

inline double siluScalar(double x) {
    const double e = std::exp(-std::abs(x));
    return x >= 0. ? x / (1. + e) : (x * e) / (1. + e);
}

inline double siluDerivScalar(double x) {
    const double e = std::exp(-std::abs(x));
    const double s = x >= 0. ? 1. / (1. + e) : e / (1. + e);
    return s * (1. + x * (1. - s));
}

QVector<double> evalSwiGLU(int H, int F, const QVector<double>& Wg, const QVector<double>& Wu,
                           const QVector<double>& Wd, const QVector<double>& x) {
    QVector<double> act(F);
    for (int f = 0; f < F; ++f) {
        double g = 0., u = 0.;
        const int off = f * H;
        for (int j = 0; j < H; ++j) {
            g += Wg[off + j] * x[j];
            u += Wu[off + j] * x[j];
        }
        act[f] = siluScalar(g) * u;
    }
    QVector<double> y(H, 0.);
    for (int h = 0; h < H; ++h) {
        double s = 0.;
        const int off = h * F;
        for (int f = 0; f < F; ++f) s += Wd[off + f] * act[f];
        y[h] = s;
    }
    return y;
}

// Dequantize one KimiStoredMatrix (rows x cols, cols % 32 == 0) into row-major doubles.
QVector<double> dequantizeKimiMXFP4(const KimiStoredMatrix& m, const QString& phase, const Progress& pg) {
    require(m.rows > 0 && m.cols > 0 && m.cols % 32 == 0 &&
            m.packed.size() == qint64(m.rows) * m.cols / 2 &&
            m.scales.size() == qint64(m.rows) * m.cols / 32,
            "Invalid MXFP4 matrix geometry for dequantization");
    constexpr double levels[]{0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.};
    QVector<double> out(m.rows * m.cols);
    const auto* p = reinterpret_cast<const uchar*>(m.packed.constData());
    const auto* s = reinterpret_cast<const uchar*>(m.scales.constData());
    const int ng = m.cols / 32;
    for (int r = 0; r < m.rows; ++r) {
        if (!(r & 127)) report(pg, phase, r, m.rows);
        double* dst = out.data() + r * m.cols;
        for (int g = 0; g < ng; ++g) {
            const int blk = r * ng + g;
            const int exp = s[blk];
            require(exp != 255, "Reserved MXFP4 exponent during dequantization");
            const double scale = std::ldexp(1., exp - 127);
            const uchar* pb = p + 16 * blk;
            for (int c = 0; c < 16; ++c) {
                const int b = pb[c];
                dst[32 * g + 2 * c] = levels[b & 15] * scale;
                dst[32 * g + 2 * c + 1] = levels[b >> 4] * scale;
            }
        }
    }
    report(pg, phase, m.rows, m.rows);
    return out;
}

AuthenticActivations readAuthenticActivations(const QString& path, const QString& expectedCheckpointSHA, int expectedHidden) {
    QFile f(path);
    require(f.open(QIODevice::ReadOnly) && f.size() > 0 && f.size() <= qint64(64 * MiB),
            "Authentic activation file missing or exceeds 64 MiB");
    const QByteArray raw = f.readAll();
    const QString fileSha = digest(raw);
    const QJsonObject o = object(raw);
    require(o["schema"].toString() == "weightlab.authentic-activations/1",
            "Expected schema weightlab.authentic-activations/1");
    require(o.contains("synthetic") && o["synthetic"].isBool() && !o["synthetic"].toBool(),
            "Synthetic data and synthetic distillation traces are strictly prohibited");
    AuthenticActivations out;
    out.fileSHA256 = fileSha;
    out.datasetName = o["datasetName"].toString().trimmed();
    require(!out.datasetName.isEmpty() && out.datasetName.size() <= 200, "Authentic datasetName required");
    out.datasetSHA256 = hexHash(o["datasetSHA256"]);
    out.checkpointSHA256 = hexHash(o["checkpointSHA256"]);
    if (!expectedCheckpointSHA.isEmpty()) {
        require(out.checkpointSHA256 == expectedCheckpointSHA,
                "Activation capture checkpointSHA256 does not match unmodified target SafeTensors checkpoint");
    }
    out.layer = int(integer(o["layer"], 0, 1024, "layer"));
    out.hidden = int(integer(o["hidden"], 1, 16384, "hidden"));
    if (expectedHidden > 0) {
        require(out.hidden == expectedHidden, "Activation hidden width disagrees with target SafeTensors header");
    }
    out.captureSource = o["captureSource"].toString().trimmed();
    if (out.captureSource.isEmpty()) out.captureSource = "unspecified";
    out.captureHook = o["captureHook"].toString().trimmed();
    out.precedingTransformerExecuted = o["precedingTransformerExecuted"].isBool() && o["precedingTransformerExecuted"].toBool();
    out.independentHeldOutDeclared = o["independentHeldOut"].isBool() && o["independentHeldOut"].toBool();

    auto parseList = [&](const QString& key, QStringList& idsOut, bool& anyIdPresent, bool& allIdsValid) {
        require(o[key].isArray(), "Missing activation array: " + key);
        const auto arr = o[key].toArray();
        require(!arr.isEmpty() && arr.size() <= 4096, "Activation array must contain 1..4096 vectors: " + key);
        const QJsonArray topIds = o[key + "ExampleIds"].toArray();
        const bool hasTopIds = !topIds.isEmpty();
        QVector<QVector<double>> res;
        res.reserve(arr.size());
        for (int idx = 0; idx < arr.size(); ++idx) {
            const auto& item = arr[idx];
            QString exId;
            if (item.isObject()) {
                exId = item.toObject()["exampleId"].toString().trimmed();
            } else if (hasTopIds && idx < topIds.size()) {
                exId = topIds[idx].toString().trimmed();
            }
            if (!exId.isEmpty()) {
                anyIdPresent = true;
                idsOut << exId;
            } else {
                allIdsValid = false;
            }
            const auto row = item.isObject() ? item.toObject()["values"].toArray() : item.toArray();
            require(row.size() == out.hidden, "Activation vector width mismatch in " + key);
            QVector<double> v(out.hidden);
            for (int j = 0; j < out.hidden; ++j) {
                const double val = row[j].toDouble(std::numeric_limits<double>::quiet_NaN());
                require(std::isfinite(val) && std::abs(val) <= 1e6, "Non-finite or out-of-envelope activation value");
                v[j] = val;
            }
            res << v;
        }
        return res;
    };
    QStringList calIds, evalIds;
    bool calAnyId = false, evalAnyId = false;
    bool calAllIds = true, evalAllIds = true;
    out.calibration = parseList("calibration", calIds, calAnyId, calAllIds);
    out.heldOut = parseList("heldOut", evalIds, evalAnyId, evalAllIds);

    const bool anyIds = calAnyId || evalAnyId;
    const bool idsConsistent = !anyIds || (calAllIds && evalAllIds);
    QSet<QString> calIdSet;
    for (const QString& id : calIds) calIdSet.insert(id);
    int idOverlap = 0;
    for (const QString& id : evalIds) {
        if (calIdSet.contains(id)) ++idOverlap;
    }
    auto vecKey = [](const QVector<double>& v) {
        QByteArray bytes(v.size() * int(sizeof(double)), Qt::Uninitialized);
        for (int i = 0; i < v.size(); ++i) {
            const double normalized = (v[i] == 0.0) ? 0.0 : v[i];
            std::memcpy(bytes.data() + i * int(sizeof(double)), &normalized, sizeof(double));
        }
        return digest(bytes);
    };
    QSet<QString> calVecSet;
    for (const auto& v : out.calibration) calVecSet.insert(vecKey(v));
    int vecOverlap = 0;
    for (const auto& v : out.heldOut) {
        if (calVecSet.contains(vecKey(v))) ++vecOverlap;
    }
    out.overlapCount = idOverlap + vecOverlap;
    out.calibrationHeldOutDisjoint = idsConsistent && (idOverlap == 0) && (vecOverlap == 0);
    return out;
}

TargetSlotLayout inspectTargetSlotLayout(const Model& m, int layer, int slot) {
    TargetSlotLayout out;
    out.layer = layer;
    out.slot = slot;
    if (m.format != "SafeTensors" || m.expertInterchange || m.readOnlySourceShard || m.stale) {
        out.error = "Target must be a single editable native SafeTensors checkpoint";
        return out;
    }
    QMap<QString, Tensor> byName;
    for (const auto& t : m.tensors) byName[t.name] = t;
    const QStringList prefixes{
        QString("model.language_model.layers.%1.mlp.").arg(layer),
        QString("model.layers.%1.mlp.").arg(layer)
    };
    for (const QString& base : prefixes) {
        const QString packedGateUp = base + "experts.gate_up_proj";
        const QString packedDown = base + "experts.down_proj";
        const QString packedGateUpW = packedGateUp + ".weight";
        const QString packedDownW = packedDown + ".weight";
        const QString guName = byName.contains(packedGateUp) ? packedGateUp : (byName.contains(packedGateUpW) ? packedGateUpW : QString{});
        const QString dnName = byName.contains(packedDown) ? packedDown : (byName.contains(packedDownW) ? packedDownW : QString{});
        if (!guName.isEmpty() && !dnName.isEmpty()) {
            const auto& gu = byName[guName];
            const auto& dn = byName[dnName];
            const QStringList allowed{"BF16", "F16", "F32"};
            if (!allowed.contains(gu.dtype) || gu.dtype != dn.dtype) {
                out.error = "Target packed gate_up_proj/down_proj dtype unsupported or mismatched";
                return out;
            }
            if (gu.shape.size() != 3 || dn.shape.size() != 3) {
                out.error = "Expected rank-3 packed experts.gate_up_proj {E,2F,H} and experts.down_proj {E,H,F}";
                return out;
            }
            const U64 E = gu.shape[0], twoF = gu.shape[1], H = gu.shape[2];
            if (E == 0 || twoF == 0 || (twoF % 2) != 0 || H == 0) {
                out.error = "Invalid packed expert tensor dimensions";
                return out;
            }
            const U64 F = twoF / 2;
            if (dn.shape != QVector<U64>{E, H, F}) {
                out.error = "Target experts.down_proj shape disagrees with experts.gate_up_proj";
                return out;
            }
            if (slot < 0 || U64(slot) >= E) {
                out.error = "Target expert slot out of range for SafeTensors header";
                return out;
            }
            const U64 unit = U64(safeType(gu.dtype).unit);
            const U64 guSliceBytes = twoF * H * unit;
            const U64 dnSliceBytes = H * F * unit;
            out.valid = true;
            out.layoutKind = "packed-gate-up";
            out.dtype = gu.dtype;
            out.expertCount = int(E);
            out.hidden = int(H);
            out.intermediate = int(F);
            out.slices << TargetSlotLayout::Slice{"gate_up_proj", gu.name, {twoF, H}, gu.offset + U64(slot) * guSliceBytes, guSliceBytes};
            out.slices << TargetSlotLayout::Slice{"down_proj", dn.name, {H, F}, dn.offset + U64(slot) * dnSliceBytes, dnSliceBytes};
            return out;
        }
        // Check native stacked or split gate_proj / up_proj / down_proj
        const QString gStacked = base + "experts.gate_proj.weight";
        const QString uStacked = base + "experts.up_proj.weight";
        const QString dStacked = base + "experts.down_proj.weight";
        if (byName.contains(gStacked) && byName.contains(uStacked) && byName.contains(dStacked)) {
            const auto& g = byName[gStacked], &u = byName[uStacked], &d = byName[dStacked];
            const QStringList allowed{"BF16", "F16", "F32"};
            if (!allowed.contains(g.dtype) || g.dtype != u.dtype || g.dtype != d.dtype ||
                g.shape.size() != 3 || u.shape != g.shape || d.shape.size() != 3) {
                out.error = "Stacked expert tensor dtype or rank mismatch";
                return out;
            }
            const U64 E = g.shape[0], F = g.shape[1], H = g.shape[2];
            if (d.shape != QVector<U64>{E, H, F} || slot < 0 || U64(slot) >= E) {
                out.error = "Stacked expert geometry or slot index invalid";
                return out;
            }
            const U64 unit = U64(safeType(g.dtype).unit);
            const U64 slotBytes = F * H * unit;
            out.valid = true;
            out.layoutKind = "stacked-split";
            out.dtype = g.dtype;
            out.expertCount = int(E);
            out.hidden = int(H);
            out.intermediate = int(F);
            out.slices << TargetSlotLayout::Slice{"gate_proj", g.name, {F, H}, g.offset + U64(slot) * slotBytes, slotBytes};
            out.slices << TargetSlotLayout::Slice{"up_proj", u.name, {F, H}, u.offset + U64(slot) * slotBytes, slotBytes};
            out.slices << TargetSlotLayout::Slice{"down_proj", d.name, {H, F}, d.offset + U64(slot) * slotBytes, slotBytes};
            return out;
        }
        const QString gSplit = base + QString("experts.%1.gate_proj.weight").arg(slot);
        const QString uSplit = base + QString("experts.%1.up_proj.weight").arg(slot);
        const QString dSplit = base + QString("experts.%1.down_proj.weight").arg(slot);
        if (byName.contains(gSplit) && byName.contains(uSplit) && byName.contains(dSplit)) {
            const auto& g = byName[gSplit], &u = byName[uSplit], &d = byName[dSplit];
            const QStringList allowed{"BF16", "F16", "F32"};
            if (!allowed.contains(g.dtype) || g.dtype != u.dtype || g.dtype != d.dtype ||
                g.shape.size() != 2 || u.shape != g.shape || d.shape.size() != 2) {
                out.error = "Split expert tensor dtype or rank mismatch";
                return out;
            }
            const U64 F = g.shape[0], H = g.shape[1];
            if (d.shape != QVector<U64>{H, F}) {
                out.error = "Split down_proj shape disagrees with gate_proj/up_proj";
                return out;
            }
            out.valid = true;
            out.layoutKind = "split";
            out.dtype = g.dtype;
            out.expertCount = slot + 1;
            out.hidden = int(H);
            out.intermediate = int(F);
            out.slices << TargetSlotLayout::Slice{"gate_proj", g.name, {F, H}, g.offset, g.bytes};
            out.slices << TargetSlotLayout::Slice{"up_proj", u.name, {F, H}, u.offset, u.bytes};
            out.slices << TargetSlotLayout::Slice{"down_proj", d.name, {H, F}, d.offset, d.bytes};
            return out;
        }
    }
    out.error = QString("No native bias-free SwiGLU expert tensors found at layer %1 slot %2").arg(layer).arg(slot);
    return out;
}

struct LocalFoldFitResult {
    QVector<double> WgFP64, WuFP64, WdFP64;
    QVector<double> WgQuant, WuQuant, WdQuant;
    QByteArray gateUpBytes, gateBytes, upBytes, downBytes;
    bool quantOverflow = false;
    QJsonObject normCalibration;
    QJsonObject domainEnvelope;
    QJsonObject heldOutMetrics;
    QJsonObject bf16Rounding;
    double heldOutRelativeL2 = 0.;
    double heldOutCosine = 0.;
    int outOfDomainCount = 0;
};

LocalFoldFitResult fitLocalSwiGLUFromKimi(
    const KimiRegion& kimi,
    const KimiAdapterPlane& downAdapter,
    const KimiAdapterPlane& normAdapter,
    const KimiAdapterPlane& upAdapter,
    int H, int F,
    const QString& targetDtype,
    const QVector<QVector<double>>& calX,
    const QVector<QVector<double>>& evalX,
    double domainMargin,
    const Progress& pg)
{
    require(kimi.matrix.size() == 3, "Kimi expert requires w1, w2, w3");
    const int L = kimi.matrix[0].cols;
    const int Fk = kimi.matrix[0].rows;
    require(downAdapter.dims == QVector<U64>{U64(L), U64(H)} &&
            normAdapter.dims == QVector<U64>{U64(L)} &&
            upAdapter.dims == QVector<U64>{U64(H), U64(L)},
            "Adapter dimensions disagree with Kimi latent width or target hidden width");
    require(!calX.isEmpty() && !evalX.isEmpty(), "Non-empty calibration and held-out activations required");

    const int Ncal = calX.size(), Neval = evalX.size();

    // 1. Measure empirical activation domain envelope on calibration and held-out sets.
    double calMinNorm = std::numeric_limits<double>::infinity(), calMaxNorm = 0., calSumNorm = 0.;
    QVector<double> calNorms(Ncal);
    for (int n = 0; n < Ncal; ++n) {
        const double r = vecNorm2(calX[n]);
        calNorms[n] = r;
        calMinNorm = qMin(calMinNorm, r);
        calMaxNorm = qMax(calMaxNorm, r);
        calSumNorm += r;
    }
    require(calMaxNorm > 0., "Calibration activations cannot be identically zero");
    const double domainLimit = calMaxNorm * domainMargin;
    double evalMinNorm = std::numeric_limits<double>::infinity(), evalMaxNorm = 0., evalSumNorm = 0.;
    int outOfDomain = 0;
    for (int m = 0; m < Neval; ++m) {
        const double r = vecNorm2(evalX[m]);
        evalMinNorm = qMin(evalMinNorm, r);
        evalMaxNorm = qMax(evalMaxNorm, r);
        evalSumNorm += r;
        if (r > domainLimit) ++outOfDomain;
    }

    // Compact empirical domain sample weights (normalized, inverse-radius stabilized).
    QVector<double> weights(Ncal, 1. / double(Ncal));
    double wSum = 0.;
    for (int n = 0; n < Ncal; ++n) {
        const double ratio = calNorms[n] / calMaxNorm;
        weights[n] = 1. / (0.25 + ratio * ratio);
        wSum += weights[n];
    }
    for (int n = 0; n < Ncal; ++n) weights[n] /= wSum;

    // 2. Evaluate exact full Kimi operator on calibration & held-out activations.
    report(pg, "Evaluating full Kimi operator on calibration activations", 0, Ncal);
    QVector<QVector<double>> calY(Ncal), calLatOut(Ncal), calGate(Ncal), calUp(Ncal), calMixed(Ncal);
    QVector<double> calInvRms(Ncal);
    QVector<QVector<double>> calPreNormUp(Ncal);
    for (int n = 0; n < Ncal; ++n) {
        if (!(n & 7)) report(pg, "Evaluating full Kimi operator on calibration activations", n, Ncal);
        const auto lat = kimiAdapterProduct(downAdapter, calX[n], "", {});
        calGate[n] = kimiLatentMatvec(kimi.matrix[0], lat, "", {});
        calUp[n] = kimiLatentMatvec(kimi.matrix[2], lat, "", {});
        calMixed[n] = situProduct(calGate[n], calUp[n]);
        calLatOut[n] = kimiLatentMatvec(kimi.matrix[1], calMixed[n], "", {});
        const auto normed = kimiPostMixNorm(normAdapter, calLatOut[n], 1e-5);
        calInvRms[n] = normed.second["inverseRMS"].toDouble();
        calY[n] = kimiAdapterProduct(upAdapter, normed.first, "", {});
        // Unscaled (gamma * y_lat) projected by upAdapter for optimal empirical norm calibration
        QVector<double> gammaLat(L);
        for (int j = 0; j < L; ++j)
            gammaLat[j] = calLatOut[n][j] * kimiBF16Word(reinterpret_cast<const uchar*>(normAdapter.bytes.constData() + 2 * j));
        calPreNormUp[n] = kimiAdapterProduct(upAdapter, gammaLat, "", {});
    }

    report(pg, "Evaluating full Kimi operator on held-out activations", 0, Neval);
    QVector<QVector<double>> evalY(Neval), evalPreNormUp(Neval);
    QVector<double> evalInvRms(Neval);
    for (int m = 0; m < Neval; ++m) {
        if (!(m & 7)) report(pg, "Evaluating full Kimi operator on held-out activations", m, Neval);
        const auto lat = kimiAdapterProduct(downAdapter, evalX[m], "", {});
        const auto latOut = fullBudgetLatent(kimi, lat, {}, "");
        const auto normed = kimiPostMixNorm(normAdapter, latOut, 1e-5);
        evalInvRms[m] = normed.second["inverseRMS"].toDouble();
        evalY[m] = kimiAdapterProduct(upAdapter, normed.first, "", {});
        QVector<double> gammaLat(L);
        for (int j = 0; j < L; ++j)
            gammaLat[j] = latOut[j] * kimiBF16Word(reinterpret_cast<const uchar*>(normAdapter.bytes.constData() + 2 * j));
        evalPreNormUp[m] = kimiAdapterProduct(upAdapter, gammaLat, "", {});
    }

    // 3. Empirical post-aggregate RMSNorm calibration & non-additivity error bounds.
    double alphaNum = 0., alphaDen = 0.;
    double invMin = std::numeric_limits<double>::infinity(), invMax = 0., invMean = 0.;
    for (int n = 0; n < Ncal; ++n) {
        invMin = qMin(invMin, calInvRms[n]);
        invMax = qMax(invMax, calInvRms[n]);
        invMean += weights[n] * calInvRms[n];
        double dot = 0., vv = 0.;
        for (int h = 0; h < H; ++h) {
            dot += calPreNormUp[n][h] * calY[n][h];
            vv += calPreNormUp[n][h] * calPreNormUp[n][h];
        }
        alphaNum += weights[n] * dot;
        alphaDen += weights[n] * vv;
    }
    const double alphaEmp = alphaDen > 0. ? (alphaNum / alphaDen) : invMean;
    double invVar = 0.;
    for (int n = 0; n < Ncal; ++n) {
        const double d = calInvRms[n] - invMean;
        invVar += weights[n] * d * d;
    }
    const double invStd = std::sqrt(qMax(0., invVar));

    // Measure single-slot empirical norm-folding error on held-out activations.
    double normFoldErrSq = 0., evalYSq = 0.;
    double maxSingleSlotScaleDev = 0.;
    for (int m = 0; m < Neval; ++m) {
        if (evalInvRms[m] > 0.) {
            maxSingleSlotScaleDev = qMax(maxSingleSlotScaleDev, std::abs(1. - alphaEmp / evalInvRms[m]));
        }
        for (int h = 0; h < H; ++h) {
            const double approx = alphaEmp * evalPreNormUp[m][h];
            const double diff = approx - evalY[m][h];
            normFoldErrSq += diff * diff;
            evalYSq += evalY[m][h] * evalY[m][h];
        }
    }
    const double singleSlotNormRelL2 = evalYSq > 0. ? std::sqrt(normFoldErrSq / evalYSq) : 0.;
    // Co-activation non-additivity bounds: when co-activated with another expert of relative energy rho,
    // exact post-aggregate RMSNorm scales by 1/sqrt(1 + rho^2) relative to solo RMS (ignoring eps).
    const double coActEqualEnergyDelta = std::abs(1. - 1. / std::sqrt(2.)); // ~0.2929 for rho=1
    const double coActDoubleEnergyDelta = std::abs(1. - 1. / std::sqrt(5.)); // ~0.5528 for rho=2
    const double worstCaseNonAdditivityBound = maxSingleSlotScaleDev + coActDoubleEnergyDelta;

    // 4. Activation-weighted SVD initialization over the compact empirical domain.
    report(pg, "Computing activation-weighted SVD initialization", 0, 3);
    // Compute Gram matrix of weighted calibration inputs X_w (H x Ncal) -> Gram is Ncal x Ncal (or H x H if H < Ncal).
    QVector<double> basis; // H x r orthonormal columns (row-major: h * r + k)
    int svdRank = 0;
    if (Ncal <= H) {
        QVector<double> gram(Ncal * Ncal, 0.);
        for (int i = 0; i < Ncal; ++i) {
            const double si = std::sqrt(weights[i]);
            for (int j = i; j < Ncal; ++j) {
                const double sj = std::sqrt(weights[j]);
                double dot = 0.;
                for (int h = 0; h < H; ++h) dot += calX[i][h] * calX[j][h];
                gram[i * Ncal + j] = gram[j * Ncal + i] = si * sj * dot;
            }
        }
        QVector<double> evals, V;
        jacobiEigenSymmetric(Ncal, gram, evals, V);
        const double tol = evals.isEmpty() ? 0. : evals[0] * 1e-10;
        for (int k = 0; k < Ncal; ++k) if (evals[k] > tol) ++svdRank;
        svdRank = qMax(1, svdRank);
        basis.fill(0., H * svdRank);
        for (int k = 0; k < svdRank; ++k) {
            const double invSigma = evals[k] > 1e-18 ? 1. / std::sqrt(evals[k]) : 0.;
            for (int h = 0; h < H; ++h) {
                double acc = 0.;
                for (int n = 0; n < Ncal; ++n) acc += std::sqrt(weights[n]) * calX[n][h] * V[n * Ncal + k];
                basis[h * svdRank + k] = acc * invSigma;
            }
        }
    } else {
        QVector<double> cov(H * H, 0.);
        for (int n = 0; n < Ncal; ++n) {
            const double wn = weights[n];
            for (int i = 0; i < H; ++i) {
                const double xi = wn * calX[n][i];
                for (int j = i; j < H; ++j) cov[i * H + j] += xi * calX[n][j];
            }
        }
        for (int i = 0; i < H; ++i) for (int j = 0; j < i; ++j) cov[i * H + j] = cov[j * H + i];
        QVector<double> evals, V;
        jacobiEigenSymmetric(H, cov, evals, V);
        const double tol = evals.isEmpty() ? 0. : evals[0] * 1e-10;
        for (int k = 0; k < H; ++k) if (evals[k] > tol) ++svdRank;
        svdRank = qMax(1, svdRank);
        basis.resize(H * svdRank);
        for (int h = 0; h < H; ++h)
            for (int k = 0; k < svdRank; ++k)
                basis[h * svdRank + k] = V[h * H + k];
    }

    // Score Kimi intermediate channels by activation-weighted empirical output energy.
    const QVector<double> w1D = dequantizeKimiMXFP4(kimi.matrix[0], "Dequantizing Kimi W1 MXFP4", pg);
    const QVector<double> w2D = dequantizeKimiMXFP4(kimi.matrix[1], "Dequantizing Kimi W2 MXFP4", pg);
    const QVector<double> w3D = dequantizeKimiMXFP4(kimi.matrix[2], "Dequantizing Kimi W3 MXFP4", pg);

    QVector<double> channelEnergy(Fk, 0.);
    for (int c = 0; c < Fk; ++c) {
        double colNormSq = 0.;
        for (int l = 0; l < L; ++l) {
            const double v = w2D[l * Fk + c] * kimiBF16Word(reinterpret_cast<const uchar*>(normAdapter.bytes.constData() + 2 * l));
            colNormSq += v * v;
        }
        double actSq = 0.;
        for (int n = 0; n < Ncal; ++n) actSq += weights[n] * calMixed[n][c] * calMixed[n][c];
        channelEnergy[c] = actSq * colNormSq;
    }
    QVector<int> rankedChannels(Fk);
    for (int c = 0; c < Fk; ++c) rankedChannels[c] = c;
    std::sort(rankedChannels.begin(), rankedChannels.end(), [&](int a, int b) {
        return channelEnergy[a] == channelEnergy[b] ? a < b : channelEnergy[a] > channelEnergy[b];
    });

    // Helper: project an H-vector onto the activation-weighted SVD subspace.
    auto projectSubspace = [&](QVector<double>& v) {
        QVector<double> coeff(svdRank, 0.);
        for (int k = 0; k < svdRank; ++k) {
            double dot = 0.;
            for (int h = 0; h < H; ++h) dot += basis[h * svdRank + k] * v[h];
            coeff[k] = dot;
        }
        v.fill(0., H);
        for (int h = 0; h < H; ++h) {
            double s = 0.;
            for (int k = 0; k < svdRank; ++k) s += basis[h * svdRank + k] * coeff[k];
            v[h] = s;
        }
    };

    // Compose top-F Kimi channels with shared BF16 down-adapter: row_f = W1[c_f] * Down_H, W3[c_f] * Down_H.
    const auto* downBytes = reinterpret_cast<const uchar*>(downAdapter.bytes.constData());
    QVector<double> Wg(F * H, 0.), Wu(F * H, 0.), Wd(H * F, 0.);
    const int initCount = qMin(F, Fk);
    for (int f = 0; f < initCount; ++f) {
        const int c = rankedChannels[f];
        QVector<double> rg(H, 0.), ru(H, 0.);
        for (int l = 0; l < L; ++l) {
            const double wg_cl = w1D[c * L + l];
            const double wu_cl = w3D[c * L + l];
            if (wg_cl == 0. && wu_cl == 0.) continue;
            const uchar* dRow = downBytes + U64(l) * H * 2;
            for (int h = 0; h < H; ++h) {
                const double d_lh = kimiBF16Word(dRow + 2 * h);
                rg[h] += wg_cl * d_lh;
                ru[h] += wu_cl * d_lh;
            }
        }
        // Compute local SiTU-to-SiLU gain scaling over calibration set for this channel.
        double gNum = 0., gDen = 0., uNum = 0., uDen = 0.;
        for (int n = 0; n < Ncal; ++n) {
            const double gn = calGate[n][c], un = calUp[n][c];
            const double e = std::exp(-std::abs(gn));
            const double sig = gn >= 0. ? 1. / (1. + e) : e / (1. + e);
            const double situG = 4. * std::tanh(gn / 4.) * sig;
            const double siluG = gn * sig;
            gNum += weights[n] * situG * siluG;
            gDen += weights[n] * siluG * siluG;
            const double situU = 25. * std::tanh(un / 25.);
            uNum += weights[n] * situU * un;
            uDen += weights[n] * un * un;
        }
        const double gScale = gDen > 1e-12 ? qBound(0.25, gNum / gDen, 1.5) : 1.;
        const double uScale = uDen > 1e-12 ? qBound(0.25, uNum / uDen, 1.5) : 1.;
        projectSubspace(rg);
        projectSubspace(ru);
        for (int h = 0; h < H; ++h) {
            Wg[f * H + h] = rg[h] * gScale;
            Wu[f * H + h] = ru[h] * uScale;
        }
    }
    // If target F > Fk, seed remaining channels with activation-weighted SVD directions.
    for (int f = initCount; f < F; ++f) {
        const int k = f % svdRank;
        for (int h = 0; h < H; ++h) {
            Wg[f * H + h] = basis[h * svdRank + k] * 0.5;
            Wu[f * H + h] = basis[h * svdRank + ((k + 1) % svdRank)] * 0.5;
        }
    }

    // 5. Weighted Local Least-Squares Variable Projection (VarPro) Solver.
    // Exact Cholesky solve for W_down given (W_gate, W_up), folding empirical RMSNorm scale into W_down.
    auto solveDown = [&](const QVector<double>& curWg, const QVector<double>& curWu,
                         QVector<double>& outWd, QVector<double>& outHact,
                         QVector<double>& outG, QVector<double>& outU, double& outLoss) -> bool {
        outG.resize(Ncal * F);
        outU.resize(Ncal * F);
        outHact.resize(Ncal * F);
        for (int n = 0; n < Ncal; ++n) {
            for (int f = 0; f < F; ++f) {
                double g = 0., u = 0.;
                const int off = f * H;
                for (int h = 0; h < H; ++h) {
                    g += curWg[off + h] * calX[n][h];
                    u += curWu[off + h] * calX[n][h];
                }
                outG[n * F + f] = g;
                outU[n * F + f] = u;
                outHact[n * F + f] = siluScalar(g) * u;
            }
        }
        // Normal equations: G = H_act^T W H_act + lambda I, B = H_act^T W Y
        QVector<double> G(F * F, 0.), B(F * H, 0.);
        for (int n = 0; n < Ncal; ++n) {
            const double wn = weights[n];
            const double* hn = outHact.constData() + n * F;
            for (int i = 0; i < F; ++i) {
                const double whi = wn * hn[i];
                for (int j = i; j < F; ++j) G[i * F + j] += whi * hn[j];
                for (int h = 0; h < H; ++h) B[i * H + h] += whi * calY[n][h];
            }
        }
        double trace = 0.;
        for (int i = 0; i < F; ++i) {
            trace += G[i * F + i];
            for (int j = 0; j < i; ++j) G[i * F + j] = G[j * F + i];
        }
        const double lambda = qMax(1e-8, 1e-6 * (trace / double(F)));
        for (int i = 0; i < F; ++i) G[i * F + i] += lambda;

        QVector<double> WdT; // F x H
        if (!solveCholeskySPD(F, H, G, B, WdT)) return false;
        outWd.resize(H * F);
        for (int h = 0; h < H; ++h)
            for (int f = 0; f < F; ++f)
                outWd[h * F + f] = WdT[f * H + h];

        double loss = 0.;
        for (int n = 0; n < Ncal; ++n) {
            const double wn = weights[n];
            const double* hn = outHact.constData() + n * F;
            for (int h = 0; h < H; ++h) {
                double pred = 0.;
                const int off = h * F;
                for (int f = 0; f < F; ++f) pred += outWd[off + f] * hn[f];
                const double r = pred - calY[n][h];
                loss += 0.5 * wn * r * r;
            }
        }
        outLoss = loss;
        return std::isfinite(loss);
    };

    QVector<double> Hact, Gval, Uval;
    double bestLoss = 0.;
    require(solveDown(Wg, Wu, Wd, Hact, Gval, Uval, bestLoss), "Initial weighted least-squares Cholesky solve failed");

    // Bounded Variable-Projection local least-squares refinement (guaranteed monotone non-increasing loss).
    const int maxIters = (H <= 64 && F <= 64) ? 24 : 8;
    double stepSize = 1.0;
    for (int iter = 0; iter < maxIters; ++iter) {
        report(pg, "Refining local SwiGLU fit (VarPro least-squares)", iter, maxIters);
        if (bestLoss <= 1e-14) break;
        QVector<double> gradWg(F * H, 0.), gradWu(F * H, 0.);
        for (int n = 0; n < Ncal; ++n) {
            const double wn = weights[n];
            const double* hn = Hact.constData() + n * F;
            QVector<double> res(H);
            for (int h = 0; h < H; ++h) {
                double pred = 0.;
                const int off = h * F;
                for (int f = 0; f < F; ++f) pred += Wd[off + f] * hn[f];
                res[h] = wn * (pred - calY[n][h]);
            }
            for (int f = 0; f < F; ++f) {
                double dLdh = 0.;
                for (int h = 0; h < H; ++h) dLdh += Wd[h * F + f] * res[h];
                const double g = Gval[n * F + f], u = Uval[n * F + f];
                const double dLdg = dLdh * u * siluDerivScalar(g);
                const double dLdu = dLdh * siluScalar(g);
                const int off = f * H;
                for (int h = 0; h < H; ++h) {
                    const double xnh = calX[n][h];
                    gradWg[off + h] += dLdg * xnh;
                    gradWu[off + h] += dLdu * xnh;
                }
            }
        }
        double gradNormSq = 0.;
        for (double v : gradWg) gradNormSq += v * v;
        for (double v : gradWu) gradNormSq += v * v;
        const double gradNorm = std::sqrt(gradNormSq);
        if (gradNorm <= 1e-12) break;

        bool accepted = false;
        double curStep = stepSize;
        for (int ls = 0; ls < 8; ++ls) {
            QVector<double> candWg = Wg, candWu = Wu;
            const double scale = curStep / gradNorm;
            for (int i = 0; i < F * H; ++i) {
                candWg[i] -= scale * gradWg[i];
                candWu[i] -= scale * gradWu[i];
            }
            QVector<double> candWd, candH, candG, candU;
            double candLoss = 0.;
            if (solveDown(candWg, candWu, candWd, candH, candG, candU, candLoss) && candLoss < bestLoss) {
                Wg = std::move(candWg);
                Wu = std::move(candWu);
                Wd = std::move(candWd);
                Hact = std::move(candH);
                Gval = std::move(candG);
                Uval = std::move(candU);
                bestLoss = candLoss;
                stepSize = qMin(2.0, curStep * 1.3);
                accepted = true;
                break;
            }
            curStep *= 0.4;
        }
        if (!accepted) break;
    }

    // 6. Quantize fitted matrices to native target dtype (BF16 / F16 / F32) and measure rounding error.
    LocalFoldFitResult res;
    res.WgFP64 = Wg;
    res.WuFP64 = Wu;
    res.WdFP64 = Wd;
    res.outOfDomainCount = outOfDomain;

    double gMaxErr = 0., uMaxErr = 0., dMaxErr = 0.;
    double gRelErr = 0., uRelErr = 0., dRelErr = 0.;
    U64 gRounded = 0, uRounded = 0, dRounded = 0;
    bool gOv = false, uOv = false, dOv = false;
    res.gateBytes = encodeScalarVector(Wg, targetDtype, gMaxErr, gRelErr, gRounded, gOv);
    res.upBytes = encodeScalarVector(Wu, targetDtype, uMaxErr, uRelErr, uRounded, uOv);
    res.downBytes = encodeScalarVector(Wd, targetDtype, dMaxErr, dRelErr, dRounded, dOv);
    res.quantOverflow = gOv || uOv || dOv;
    res.gateUpBytes = res.gateBytes + res.upBytes;

    if (!res.quantOverflow) {
        res.WgQuant = decodeScalarBytes(res.gateBytes, targetDtype);
        res.WuQuant = decodeScalarBytes(res.upBytes, targetDtype);
        res.WdQuant = decodeScalarBytes(res.downBytes, targetDtype);
    }

    // 7. Held-out verification against exact full Kimi operator.
    double fp64ErrSq = 0., quantErrSq = 0., bf16DeltaSq = 0., fp64OutSq = 0., targetOutSq = 0., quantOutSq = 0.;
    double quantDot = 0., quantMaxAbs = 0., bf16DeltaMaxAbs = 0.;
    double sumCosine = 0.;
    int cosCount = 0;
    for (int m = 0; m < Neval; ++m) {
        const auto yFp64 = evalSwiGLU(H, F, Wg, Wu, Wd, evalX[m]);
        const auto yQuant = res.quantOverflow ? QVector<double>(H, 0.) : evalSwiGLU(H, F, res.WgQuant, res.WuQuant, res.WdQuant, evalX[m]);
        double mDot = 0., mA = 0., mB = 0.;
        for (int h = 0; h < H; ++h) {
            const double yt = evalY[m][h], yf = yFp64[h], yq = yQuant[h];
            const double ef = yf - yt, eq = yq - yt, eb = yq - yf;
            fp64ErrSq += ef * ef;
            quantErrSq += eq * eq;
            bf16DeltaSq += eb * eb;
            fp64OutSq += yf * yf;
            targetOutSq += yt * yt;
            quantOutSq += yq * yq;
            quantDot += yt * yq;
            quantMaxAbs = qMax(quantMaxAbs, std::abs(eq));
            bf16DeltaMaxAbs = qMax(bf16DeltaMaxAbs, std::abs(eb));
            mDot += yt * yq;
            mA += yt * yt;
            mB += yq * yq;
        }
        if (mA > 0. && mB > 0.) {
            sumCosine += qBound(-1., mDot / (std::sqrt(mA) * std::sqrt(mB)), 1.);
            ++cosCount;
        }
    }
    const double fp64RelL2 = targetOutSq > 0. ? std::sqrt(fp64ErrSq / targetOutSq) : 0.;
    const double quantRelL2 = targetOutSq > 0. ? std::sqrt(quantErrSq / targetOutSq) : 0.;
    const double bf16OutRelL2 = fp64OutSq > 0. ? std::sqrt(bf16DeltaSq / fp64OutSq) : 0.;
    const double aggCosine = (targetOutSq > 0. && quantOutSq > 0.) ? qBound(-1., quantDot / (std::sqrt(targetOutSq) * std::sqrt(quantOutSq)), 1.) : 0.;
    const double meanCosine = cosCount > 0 ? sumCosine / double(cosCount) : 0.;

    res.heldOutRelativeL2 = quantRelL2;
    res.heldOutCosine = aggCosine;

    res.domainEnvelope = {
        {"calibrationCount", Ncal},
        {"heldOutCount", Neval},
        {"calibrationRadius", calMaxNorm},
        {"calibrationMinNorm", calMinNorm},
        {"calibrationMeanNorm", calSumNorm / double(Ncal)},
        {"heldOutMinNorm", evalMinNorm},
        {"heldOutMeanNorm", evalSumNorm / double(Neval)},
        {"heldOutMaxNorm", evalMaxNorm},
        {"domainMargin", domainMargin},
        {"domainRadiusLimit", domainLimit},
        {"outOfDomainCount", outOfDomain},
        {"domainEnvelopePassed", outOfDomain == 0}
    };

    res.normCalibration = {
        {"rmsNormEpsilon", 1e-5},
        {"empiricalInverseRMS", alphaEmp},
        {"foldedIntoDownProj", true},
        {"calibrationInvRmsMin", invMin},
        {"calibrationInvRmsMean", invMean},
        {"calibrationInvRmsMax", invMax},
        {"calibrationInvRmsStd", invStd},
        {"singleSlotNormRelativeL2", singleSlotNormRelL2},
        {"nonAdditivityErrorBounds", QJsonObject{
            {"singleSlotMaxScaleDeviation", maxSingleSlotScaleDev},
            {"coActivationEqualEnergyRelativeBound", coActEqualEnergyDelta},
            {"coActivationDoubleEnergyRelativeBound", coActDoubleEnergyDelta},
            {"worstCaseNonAdditivityRelativeBound", worstCaseNonAdditivityBound},
            {"historicalMOEXv6SeparateNormRelativeL2Range", QJsonArray{0.221, 1.321}},
            {"note", "Kimi's true post-aggregate RMSNorm couples co-activated experts before shared up-projection. Folding an empirical scalar inverse-RMS into single-slot down_proj is an approximation valid only within the bounded empirical domain and does not restore exact multi-expert additivity."}
        }}
    };

    res.bf16Rounding = {
        {"targetDtype", targetDtype},
        {"roundingMode", "nearest, ties to even"},
        {"overflow", res.quantOverflow},
        {"maxAbsWeightError", qMax(gMaxErr, qMax(uMaxErr, dMaxErr))},
        {"gateRelativeWeightError", gRelErr},
        {"upRelativeWeightError", uRelErr},
        {"downRelativeWeightError", dRelErr},
        {"roundedScalars", double(gRounded + uRounded + dRounded)},
        {"outputRelativeL2", bf16OutRelL2},
        {"outputMaxAbs", bf16DeltaMaxAbs}
    };

    res.heldOutMetrics = {
        {"relativeL2Error", quantRelL2},
        {"fp64RelativeL2Error", fp64RelL2},
        {"cosineSimilarity", aggCosine},
        {"meanCosineSimilarity", meanCosine},
        {"maxAbsError", quantMaxAbs},
        {"bf16OutputRelativeL2", bf16OutRelL2},
        {"bf16OutputMaxAbs", bf16DeltaMaxAbs}
    };

    return res;
}

QJsonObject stageNativeSlotBytes(const QString& targetPath, const Model& m, const QString& expectedTargetSHA,
                                 const TargetSlotLayout& layout, const LocalFoldFitResult& fit,
                                 const QString& destination, const Progress& pg) {
    require(!destination.isEmpty() && destination.endsWith(".safetensors", Qt::CaseInsensitive) && !entryPresent(destination),
            "Choose a new .safetensors destination; existing files cannot be overwritten");
    QFile target(targetPath);
    require(target.open(QIODevice::ReadOnly), readError(targetPath));
    require(hashSegment(target, 0, m.fileBytes, nullptr, nullptr, pg, "Authenticating unmodified target checkpoint") == expectedTargetSHA &&
            U64(target.size()) == m.fileBytes,
            "Target SafeTensors checkpoint changed before staging");

    struct Edit { TargetSlotLayout::Slice slice; QByteArray payload; QString beforeSHA, afterSHA; };
    QVector<Edit> edits;
    for (const auto& s : layout.slices) {
        QByteArray payload;
        if (s.role == "gate_up_proj") payload = fit.gateUpBytes;
        else if (s.role == "gate_proj") payload = fit.gateBytes;
        else if (s.role == "up_proj") payload = fit.upBytes;
        else if (s.role == "down_proj") payload = fit.downBytes;
        else require(false, "Unexpected target slot role: " + s.role);
        require(U64(payload.size()) == s.bytes, "Fitted tensor byte length disagrees with target SafeTensors slice");
        const QString before = hashSegment(target, s.offset, s.bytes, nullptr, nullptr, pg, "Hashing original target " + s.role);
        edits << Edit{s, payload, before, digest(payload)};
    }
    std::sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) { return a.slice.offset < b.slice.offset; });

    U64 cursor = 0, plannedBytes = 0;
    for (const auto& e : edits) {
        require(e.slice.offset >= m.headerBytes && e.slice.offset >= cursor && e.slice.offset + e.slice.bytes <= m.fileBytes,
                "Target slot edit overlaps header or another slice");
        cursor = e.slice.offset + e.slice.bytes;
        plannedBytes += e.slice.bytes;
    }

    QTemporaryFile stage(QFileInfo(destination).absolutePath() + "/.weightlab-local-fold-XXXXXX");
    require(stage.open(), "Cannot create private staging file beside destination");

    struct ProtectedGap { U64 offset, length; QString sha; };
    QVector<ProtectedGap> protectedGaps;
    auto copyProtected = [&](U64 offset, U64 length) {
        if (!length) return;
        protectedGaps << ProtectedGap{offset, length, hashSegment(target, offset, length, nullptr, &stage, pg, "Copying protected target bytes")};
    };

    cursor = 0;
    for (const auto& e : edits) {
        copyProtected(cursor, e.slice.offset - cursor);
        require(stage.write(e.payload) == e.payload.size(), "Failed writing native slot slice");
        cursor = e.slice.offset + e.slice.bytes;
    }
    copyProtected(cursor, m.fileBytes - cursor);

    require(hashSegment(target, 0, m.fileBytes, nullptr, nullptr, pg, "Rechecking unmodified target") == expectedTargetSHA &&
            U64(target.size()) == m.fileBytes,
            "Target checkpoint changed during staging");
    require(stage.flush() && U64(stage.size()) == m.fileBytes, "Incomplete staged SafeTensors checkpoint");
    const QString tmpPath = stage.fileName();
    stage.close();

    QString outputSHA;
    {
        QFile verify(tmpPath);
        require(verify.open(QIODevice::ReadOnly), "Cannot reopen staged SafeTensors checkpoint");
        const auto outModel = readModelOpen(verify, tmpPath, pg);
        require(outModel.format == "SafeTensors" && outModel.headerHash == m.headerHash && outModel.fileBytes == m.fileBytes,
                "Staged checkpoint failed native SafeTensors header verification");
        for (const auto& g : protectedGaps) {
            require(hashSegment(verify, g.offset, g.length, nullptr, nullptr, pg, "Verifying protected byte range") == g.sha &&
                    hashSegment(target, g.offset, g.length, nullptr, nullptr, pg, "Comparing original protected bytes") == g.sha,
                    "Protected byte-range isolation readback failed");
        }
        for (const auto& e : edits) {
            require(hashSegment(verify, e.slice.offset, e.slice.bytes, nullptr, nullptr, pg, "Verifying staged slot " + e.slice.role) == e.afterSHA,
                    "Staged slot tensor readback mismatch");
        }
        outputSHA = hashSegment(verify, 0, m.fileBytes, nullptr, nullptr, pg, "Hashing verified staged checkpoint");
    }

    report(pg, "Committing staged native SafeTensors checkpoint", 1, 1);
    require(!entryPresent(destination), "Destination appeared before commit; no overwrite");
    require(stage.rename(destination), "Cannot commit staged checkpoint: " + stage.errorString());
    stage.setAutoRemove(false);

    QJsonArray ranges;
    for (const auto& e : edits) {
        ranges << QJsonObject{
            {"role", e.slice.role},
            {"tensorName", e.slice.tensorName},
            {"dtype", layout.dtype},
            {"start", double(e.slice.offset)},
            {"endExclusive", double(e.slice.offset + e.slice.bytes)},
            {"bytes", double(e.slice.bytes)},
            {"beforeSHA256", e.beforeSHA},
            {"afterSHA256", e.afterSHA},
            {"changesBytes", e.beforeSHA != e.afterSHA}
        };
    }
    return {
        {"staged", true},
        {"outputPath", QFileInfo(destination).fileName()},
        {"outputSHA256", outputSHA},
        {"plannedBytes", double(plannedBytes)},
        {"protectedBytes", double(m.fileBytes - plannedBytes)},
        {"nativeSafeTensorsHeaderUnchanged", true},
        {"auxiliaryNormTensorsWritten", 0},
        {"customRuntimeWrappersWritten", 0},
        {"ranges", ranges}
    };
}

QJsonObject buildLocalFoldReceipt(
    const QJsonObject& sourceDigests,
    const AuthenticActivations& acts,
    const QString& targetPath,
    const QString& targetSHA,
    const Model& targetModel,
    const TargetSlotLayout& layout,
    const LocalFoldFitResult& fit,
    double maxRelL2Threshold,
    const QString& mapName,
    const QString& destination,
    const Progress& pg)
{
    QStringList blockReasons;
    const bool targetLayerMatched = (acts.layer == layout.layer);
    const bool targetLayerDomainOk =
        acts.captureSource == "target-layer-forward" &&
        acts.precedingTransformerExecuted &&
        !acts.captureHook.isEmpty() &&
        targetLayerMatched;
    if (!targetLayerDomainOk) {
        if (acts.captureSource == "token-embedding-proxy" || !acts.precedingTransformerExecuted) {
            blockReasons << "Token-embedding proxy skips preceding transformer execution and does not establish the target layer's activation domain; staging is disabled";
        } else if (acts.captureSource != "target-layer-forward") {
            blockReasons << QString("Activation captureSource '%1' is not 'target-layer-forward'; staging requires real target-layer captured activation inputs").arg(acts.captureSource);
        }
        if (acts.captureHook.isEmpty()) {
            blockReasons << "Missing target-layer captureHook provenance for real forward-pass activations";
        }
        if (!targetLayerMatched) {
            blockReasons << QString("Activation capture layer %1 does not match target layer %2").arg(acts.layer).arg(layout.layer);
        }
    }
    const bool independentHeldOutOk = acts.independentHeldOutDeclared && acts.calibrationHeldOutDisjoint;
    if (!independentHeldOutOk) {
        if (!acts.independentHeldOutDeclared) {
            blockReasons << "Independent held-out evaluation split not attested (independentHeldOut must be true)";
        }
        if (!acts.calibrationHeldOutDisjoint) {
            blockReasons << QString("Held-out examples are not disjoint from calibration examples (%1 overlapping example/vector(s))").arg(acts.overlapCount);
        }
    }
    const bool geometryOk = layout.valid && layout.hidden == acts.hidden;
    if (!geometryOk) blockReasons << (layout.valid ? "Activation hidden width disagrees with target SafeTensors header" : layout.error);
    const bool relL2Ok = !fit.quantOverflow && fit.heldOutRelativeL2 <= maxRelL2Threshold;
    if (fit.quantOverflow) blockReasons << "Fitted weights overflow target precision";
    if (!fit.quantOverflow && fit.heldOutRelativeL2 > maxRelL2Threshold)
        blockReasons << QString("Held-out relative L2 error %1 exceeds threshold %2").arg(fit.heldOutRelativeL2, 0, 'g', 8).arg(maxRelL2Threshold, 0, 'g', 8);
    const bool domainOk = fit.outOfDomainCount == 0;
    if (!domainOk) blockReasons << QString("%1 held-out activation sample(s) fell outside the verified empirical domain radius").arg(fit.outOfDomainCount);

    const bool canStage = targetLayerDomainOk && independentHeldOutOk && geometryOk && relL2Ok && domainOk;
    QJsonObject staging{{"staged", false}, {"outputSHA256", QJsonValue(QJsonValue::Null)}};
    if (!destination.isEmpty()) {
        if (!canStage) {
            throw Error("Staging blocked by fidelity gates: " + blockReasons.join("; "));
        }
        staging = stageNativeSlotBytes(targetPath, targetModel, targetSHA, layout, fit, destination, pg);
    }

    return {
        {"schema", "weightlab.kimi-local-swiglu-fold-receipt/1"},
        {"sourceDigests", sourceDigests},
        {"dataset", QJsonObject{
            {"datasetName", acts.datasetName},
            {"datasetSHA256", acts.datasetSHA256},
            {"activationsFileSHA256", acts.fileSHA256},
            {"checkpointSHA256", acts.checkpointSHA256},
            {"captureSource", acts.captureSource},
            {"captureHook", acts.captureHook.isEmpty() ? QJsonValue(QJsonValue::Null) : QJsonValue(acts.captureHook)},
            {"precedingTransformerExecuted", acts.precedingTransformerExecuted},
            {"independentHeldOut", acts.independentHeldOutDeclared},
            {"calibrationHeldOutDisjoint", acts.calibrationHeldOutDisjoint},
            {"overlapCount", acts.overlapCount},
            {"syntheticDataUsed", false}
        }},
        {"target", QJsonObject{
            {"checkpointSHA256", targetSHA},
            {"layer", layout.layer},
            {"slot", layout.slot},
            {"layoutKind", layout.valid ? QJsonValue(layout.layoutKind) : QJsonValue(QJsonValue::Null)},
            {"dtype", layout.valid ? QJsonValue(layout.dtype) : QJsonValue(QJsonValue::Null)},
            {"hidden", layout.valid ? QJsonValue(layout.hidden) : QJsonValue(acts.hidden)},
            {"intermediate", layout.valid ? QJsonValue(layout.intermediate) : QJsonValue(QJsonValue::Null)},
            {"coordinateMap", mapName},
            {"operator", "native bias-free SwiGLU (gate_up_proj, down_proj)"}
        }},
        {"domainEnvelope", fit.domainEnvelope},
        {"normCalibration", fit.normCalibration},
        {"heldOutMetrics", fit.heldOutMetrics},
        {"bf16Rounding", fit.bf16Rounding},
        {"fidelityGates", QJsonObject{
            {"maxRelativeL2Threshold", maxRelL2Threshold},
            {"targetLayerDomainVerified", targetLayerDomainOk},
            {"independentHeldOutVerified", independentHeldOutOk},
            {"relativeL2Passed", relL2Ok},
            {"domainEnvelopePassed", domainOk},
            {"geometryMatchesHeader", geometryOk},
            {"authenticDatasetVerified", true},
            {"noCustomRuntimeOperators", true},
            {"globalEquivalenceClaimed", false},
            {"blockReasons", QJsonArray::fromStringList(blockReasons)}
        }},
        {"canStage", canStage},
        {"staging", staging},
        {"training", false},
        {"customRuntimeWrappers", false},
        {"scope", "Finite-domain local SwiGLU fit with folded empirical post-aggregate RMSNorm calibration over authentic target activations. Native staging requires real target-layer captured inputs (preceding transformer executed) and independently held-out examples; token-embedding proxies keep staging disabled. Does not claim global real-arithmetic equivalence with Kimi bounded SiTU (excluded by proveKimiSwiGLURay) or exact multi-expert post-norm additivity."}
    };
}

} // namespace

// Capture a token-embedding proxy by reading embed_tokens.weight with optional layer norm.
// NOTE: This skips preceding transformer execution and does NOT establish a target layer's
// activation domain; native staging remains disabled for proxy-only activation files.
QJsonObject captureTargetActivations(const QString& targetPath, int layer, const QString& datasetPath,
                                     const QString& destination, const Progress& pg) {
    require(destination.endsWith(".json", Qt::CaseInsensitive) && !entryPresent(destination),
            "Choose a new .json destination for captured authentic activations; no overwrite");
    QFile tf(targetPath);
    require(tf.open(QIODevice::ReadOnly), readError(targetPath));
    const Model m = readModelOpen(tf, targetPath, pg);
    require(m.format == "SafeTensors" && !m.expertInterchange && !m.readOnlySourceShard,
            "Target must be an unmodified native SafeTensors checkpoint");
    const QString targetSHA = hashSegment(tf, 0, m.fileBytes, nullptr, nullptr, pg, "Hashing unmodified target checkpoint");

    QFile df(datasetPath);
    require(df.open(QIODevice::ReadOnly) && df.size() > 0 && df.size() <= qint64(16 * MiB),
            "Authentic evaluation dataset file missing or exceeds 16 MiB");
    const QByteArray dsRaw = df.readAll();
    const QString dsSHA = digest(dsRaw);
    const QJsonObject ds = object(dsRaw);
    require(ds["schema"].toString() == "weightlab.authentic-eval-dataset/1",
            "Expected schema weightlab.authentic-eval-dataset/1");
    require(ds.contains("synthetic") && ds["synthetic"].isBool() && !ds["synthetic"].toBool(),
            "Synthetic evaluation datasets are strictly prohibited");
    const QString dsName = ds["datasetName"].toString().trimmed();
    require(!dsName.isEmpty(), "datasetName required");
    const auto calIds = ds["calibrationTokenIds"].toArray();
    const auto evalIds = ds["heldOutTokenIds"].toArray();
    require(!calIds.isEmpty() && !evalIds.isEmpty(), "Non-empty calibrationTokenIds and heldOutTokenIds required");

    QMap<QString, Tensor> byName;
    for (const auto& t : m.tensors) byName[t.name] = t;
    Tensor embed;
    for (const QString& cand : QStringList{"model.language_model.embed_tokens.weight", "model.embed_tokens.weight"}) {
        if (byName.contains(cand)) { embed = byName[cand]; break; }
    }
    require(!embed.name.isEmpty() && embed.shape.size() == 2, "Target checkpoint missing native embed_tokens.weight");
    const U64 vocab = embed.shape[0], H = embed.shape[1];
    const int eUnit = safeType(embed.dtype).unit;

    // Optional layer post_attention_layernorm (or input_layernorm) applied to produce real pre-MLP hidden states.
    QVector<double> normGamma(int(H), 1.);
    bool hasNorm = false;
    for (const QString& cand : QStringList{
            QString("model.language_model.layers.%1.post_attention_layernorm.weight").arg(layer),
            QString("model.layers.%1.post_attention_layernorm.weight").arg(layer),
            QString("model.language_model.layers.%1.input_layernorm.weight").arg(layer),
            QString("model.layers.%1.input_layernorm.weight").arg(layer)}) {
        if (byName.contains(cand) && byName[cand].shape == QVector<U64>{H}) {
            const auto& nt = byName[cand];
            normGamma = decodeScalarBytes(exact(tf, nt.offset, nt.bytes), nt.dtype);
            hasNorm = true;
            break;
        }
    }

    auto extractSplit = [&](const QJsonArray& ids) {
        QJsonArray rows;
        for (const auto& v : ids) {
            const U64 tid = integer(v, 0, vocab - 1, "tokenId");
            const QByteArray rowBytes = exact(tf, embed.offset + tid * H * U64(eUnit), H * U64(eUnit));
            auto vec = decodeScalarBytes(rowBytes, embed.dtype);
            if (hasNorm) {
                double ss = 0.;
                for (double x : vec) ss += x * x;
                const double inv = 1. / std::sqrt(ss / double(H) + 1e-6);
                for (int j = 0; j < int(H); ++j) vec[j] = vec[j] * inv * normGamma[j];
            }
            QJsonArray arr;
            for (double x : vec) arr << x;
            rows << arr;
        }
        return rows;
    };

    QSet<U64> calTokenSet;
    for (const auto& v : calIds) calTokenSet.insert(integer(v, 0, vocab - 1, "tokenId"));
    bool disjointTokenIds = true;
    for (const auto& v : evalIds) {
        if (calTokenSet.contains(integer(v, 0, vocab - 1, "tokenId"))) {
            disjointTokenIds = false;
            break;
        }
    }
    const QString proxyWarning =
        "Token-embedding proxy only: reads embed_tokens with optional layernorm and skips preceding transformer execution. "
        "Does not establish the target layer's activation domain; native staging remains disabled.";

    const QJsonObject payload{
        {"schema", "weightlab.authentic-activations/1"},
        {"synthetic", false},
        {"captureSource", "token-embedding-proxy"},
        {"precedingTransformerExecuted", false},
        {"stagingEligible", false},
        {"independentHeldOut", disjointTokenIds},
        {"proxyWarning", proxyWarning},
        {"datasetName", dsName},
        {"datasetSHA256", dsSHA},
        {"checkpointSHA256", targetSHA},
        {"layer", layer},
        {"hidden", int(H)},
        {"normApplied", hasNorm},
        {"calibration", extractSplit(calIds)},
        {"heldOut", extractSplit(evalIds)}
    };
    const QByteArray outBytes = QJsonDocument(payload).toJson(QJsonDocument::Compact);
    QTemporaryFile tmp(QFileInfo(destination).absolutePath() + "/.weightlab-acts-XXXXXX");
    require(tmp.open() && tmp.write(outBytes) == outBytes.size() && tmp.flush(), "Cannot write activation capture");
    tmp.close();
    require(!entryPresent(destination) && tmp.rename(destination), "Cannot commit activation capture; no overwrite");
    tmp.setAutoRemove(false);
    return {
        {"schema", "weightlab.authentic-activations-receipt/1"},
        {"outputPath", QFileInfo(destination).fileName()},
        {"activationsFileSHA256", digest(outBytes)},
        {"captureSource", "token-embedding-proxy"},
        {"precedingTransformerExecuted", false},
        {"stagingEligible", false},
        {"proxyWarning", proxyWarning},
        {"datasetName", dsName},
        {"datasetSHA256", dsSHA},
        {"checkpointSHA256", targetSHA},
        {"layer", layer},
        {"hidden", int(H)},
        {"calibrationCount", calIds.size()},
        {"heldOutCount", evalIds.size()},
        {"syntheticDataUsed", false}
    };
}

QJsonObject foldKimiLocalSwiGLU(
    const QString& capsulePath, const QString& indexPath, const QString& configPath,
    const QString& headerPath, const QString& adapterPath,
    const QString& targetPath, int layer, int slot,
    const QString& activationsPath, double maxRelL2Threshold, bool spread,
    const QString& destination, const QString& expectedManifest, const Progress& pg)
{
    require(std::isfinite(maxRelL2Threshold) && maxRelL2Threshold > 0. && maxRelL2Threshold <= 2.0,
            "Acceptance relative L2 threshold must be finite in (0, 2]");
    const auto source = captureKimiCapsule(capsulePath, expectedManifest, pg);
    const auto adapters = [&] {
        auto cat = readCatalog(indexPath, pg);
        auto meta = readKimiMetadata(cat, configPath, headerPath);
        return readPinnedKimiAdapters(cat, meta, adapterPath, pg);
    }();
    require(adapters.indexHash == source.region.indexDigest &&
            adapters.configHash == source.region.configDigest &&
            adapters.headerHash == source.region.headerDigest,
            "Kimi capsule and shared BF16 adapter metadata disagree");

    QFile tf(targetPath);
    require(tf.open(QIODevice::ReadOnly), readError(targetPath));
    const Model targetModel = readModelOpen(tf, targetPath, pg);
    const QString targetSHA = hashSegment(tf, 0, targetModel.fileBytes, nullptr, nullptr, pg, "Authenticating target SafeTensors checkpoint");
    const auto layout = inspectTargetSlotLayout(targetModel, layer, slot);
    const auto acts = readAuthenticActivations(activationsPath, targetSHA, 0);

    const int H = layout.valid ? layout.hidden : acts.hidden;
    const int F = layout.valid ? layout.intermediate : 512;
    const QString dtype = layout.valid ? layout.dtype : "BF16";
    require(H > 0 && H <= 3584 && F > 0 && F <= 3072, "Target SwiGLU geometry outside supported Kimi folding bounds");

    const auto ext = declaredCoordinates(7168, H, spread);
    const auto allL = declaredCoordinates(3584, 3584, false);
    const auto gatheredDown = gatherAdapter(adapters.parts[0], allL, ext);
    const auto gatheredUp = gatherAdapter(adapters.parts[2], ext, allL);

    const auto fit = fitLocalSwiGLUFromKimi(
        source.region, gatheredDown, adapters.parts[1], gatheredUp,
        H, F, dtype, acts.calibration, acts.heldOut, 1.05, pg);

    const QJsonObject sourceDigests{
        {"kimiCapsuleSHA256", source.fileSHA},
        {"kimiManifestSHA256", source.model.manifestHash},
        {"kimiExpertRangeSHA256", source.region.sourceDigest},
        {"kimiAdapterRangeSHA256", adapters.sourceHash},
        {"kimiIndexSHA256", adapters.indexHash},
        {"kimiConfigSHA256", adapters.configHash},
        {"kimiRawHeaderSHA256", adapters.headerHash},
        {"gatheredDownSHA256", gatheredDown.hash},
        {"gatheredUpSHA256", gatheredUp.hash}
    };
    return buildLocalFoldReceipt(sourceDigests, acts, targetPath, targetSHA, targetModel, layout,
                                 fit, maxRelL2Threshold, spread ? "uniform-floor-spread" : "prefix",
                                 destination, pg);
}

// Deterministic internal test harness exercising the exact same solver, verifier, and SafeTensors
// staging path on small-dimension local fixtures (never claims real-model quality).
QJsonObject verifyKimiLocalFoldCore(const QString& tmpDir) {
    constexpr int H = 8, F = 4, L = 32, Fk = 32, E = 4, layer = 0, slot = 2;

    // 1. Build a small Kimi-architecture operator (MXFP4 w1/w2/w3 + BF16 down/norm/up).
    KimiRegion kimi;
    kimi.sourceDigest = QString(64, '1');
    auto makeMX = [&](int rows, int cols, int seed) {
        KimiStoredMatrix m;
        m.rows = rows; m.cols = cols;
        m.packed.fill(0, rows * (cols / 2));
        m.scales.fill(char(125), rows * (cols / 32)); // 2^-2 = 0.25
        for (int r = 0; r < rows; ++r) {
            // Keep energy concentrated in top channels so finite-domain SwiGLU fits tightly
            const bool active = r < 4;
            for (int c = 0; c < cols; c += 2) {
                const int q0 = active ? ((r * 3 + c + seed) % 6) + 1 : ((r + c + seed) % 2);
                const int q1 = active ? ((r * 5 + c + seed) % 6) + 1 : 0;
                const int s0 = ((r + c + seed) & 1) ? (q0 ? q0 | 8 : 0) : q0;
                const int s1 = ((r + c + seed + 1) & 1) ? (q1 ? q1 | 8 : 0) : q1;
                m.packed[r * (cols / 2) + c / 2] = char((s0 & 15) | ((s1 & 15) << 4));
            }
        }
        m.packedHash = digest(m.packed);
        m.scaleHash = digest(m.scales);
        return m;
    };
    KimiStoredMatrix w1 = makeMX(Fk, L, 1); w1.name = "w1";
    KimiStoredMatrix w2 = makeMX(L, Fk, 2); w2.name = "w2";
    KimiStoredMatrix w3 = makeMX(Fk, L, 3); w3.name = "w3";
    kimi.matrix << w1 << w2 << w3;

    auto makeBF16Plane = [&](QString name, QVector<U64> dims, int seed, double amp) {
        KimiAdapterPlane p;
        p.name = name; p.dims = dims;
        const int n = int(product(dims));
        QVector<double> vals(n);
        for (int i = 0; i < n; ++i) {
            vals[i] = (dims.size() == 1) ? (0.8 + 0.4 * std::sin(double(i + seed))) : (amp * std::sin(double((i + 1) * (seed + 3)) * 0.37));
        }
        double e1 = 0., e2 = 0.; U64 rc = 0; bool ov = false;
        p.bytes = encodeScalarVector(vals, "BF16", e1, e2, rc, ov);
        require(!ov, "BF16 fixture plane overflow");
        p.hash = digest(p.bytes);
        return p;
    };
    const auto downA = makeBF16Plane("shared_down", {L, H}, 5, 0.25);
    const auto normA = makeBF16Plane("shared_post_mix_norm.weight", {L}, 7, 1.0);
    const auto upA = makeBF16Plane("shared_up", {H, L}, 11, 0.25);

    // 2. Build a native Qwen3.6-layout BF16 SafeTensors checkpoint (embed + layernorm + gate + experts.gate_up_proj + experts.down_proj).
    QJsonObject header;
    QByteArray payload;
    auto addTensor = [&](const QString& name, QVector<int> dims, int seed) {
        int n = 1;
        QJsonArray sh;
        for (int d : dims) { sh << d; n *= d; }
        QVector<double> vals(n);
        for (int i = 0; i < n; ++i) vals[i] = 0.2 * std::sin(double(i * 13 + seed) * 0.19);
        double e1 = 0., e2 = 0.; U64 rc = 0; bool ov = false;
        const QByteArray bytes = encodeScalarVector(vals, "BF16", e1, e2, rc, ov);
        const int start = payload.size();
        payload += bytes;
        header[name] = QJsonObject{{"dtype", "BF16"}, {"shape", sh}, {"data_offsets", QJsonArray{start, payload.size()}}};
    };
    addTensor("model.language_model.embed_tokens.weight", {64, H}, 1);
    addTensor("model.language_model.layers.0.post_attention_layernorm.weight", {H}, 2);
    addTensor("model.language_model.layers.0.mlp.gate.weight", {E, H}, 3);
    addTensor("model.language_model.layers.0.mlp.experts.gate_up_proj", {E, 2 * F, H}, 4);
    addTensor("model.language_model.layers.0.mlp.experts.down_proj", {E, H, F}, 5);
    const QByteArray hdrJson = QJsonDocument(header).toJson(QJsonDocument::Compact);
    QByteArray prefix(8, '\0');
    qToLittleEndian<quint64>(quint64(hdrJson.size()), reinterpret_cast<uchar*>(prefix.data()));
    const QString targetPath = QDir(tmpDir).filePath("qwen36-layout-target.safetensors");
    {
        QFile f(targetPath);
        require(f.open(QIODevice::WriteOnly | QIODevice::NewOnly), "Write target fixture");
        require(f.write(prefix + hdrJson + payload) == prefix.size() + hdrJson.size() + payload.size(), "Write target bytes");
    }

    // 3. Capture token-embedding proxy from the unmodified target checkpoint and verify staging stays disabled.
    QJsonArray calIds, evalIds;
    for (int i = 0; i < 24; ++i) calIds << i;
    for (int i = 24; i < 36; ++i) evalIds << i;
    const QString dsPath = QDir(tmpDir).filePath("eval-dataset.json");
    {
        QFile f(dsPath);
        require(f.open(QIODevice::WriteOnly | QIODevice::NewOnly), "Write dataset fixture");
        const QJsonObject ds{{"schema", "weightlab.authentic-eval-dataset/1"}, {"synthetic", false},
                             {"datasetName", "local-verification-corpus"}, {"calibrationTokenIds", calIds}, {"heldOutTokenIds", evalIds}};
        f.write(QJsonDocument(ds).toJson(QJsonDocument::Compact));
    }
    const QString proxyActsPath = QDir(tmpDir).filePath("captured-proxy-activations.json");
    const auto capReceipt = captureTargetActivations(targetPath, layer, dsPath, proxyActsPath);
    require(capReceipt["syntheticDataUsed"] == false &&
            capReceipt["captureSource"].toString() == "token-embedding-proxy" &&
            capReceipt["precedingTransformerExecuted"].toBool() == false &&
            capReceipt["stagingEligible"].toBool() == false &&
            capReceipt["calibrationCount"].toInt() == 24 && capReceipt["heldOutCount"].toInt() == 12,
            "Token-embedding proxy capture receipt mismatch");

    // 4. Verify strict refusal of synthetic datasets.
    const QString synthPath = QDir(tmpDir).filePath("synthetic-activations.json");
    {
        QFile f(synthPath);
        require(f.open(QIODevice::WriteOnly | QIODevice::NewOnly), "Write synthetic control");
        QFile orig(proxyActsPath);
        require(orig.open(QIODevice::ReadOnly), "Read captured proxy acts");
        auto obj = object(orig.readAll());
        obj["synthetic"] = true;
        f.write(QJsonDocument(obj).toJson(QJsonDocument::Compact));
    }
    bool synthRefused = false;
    try { (void)readAuthenticActivations(synthPath, "", H); } catch (const std::exception&) { synthRefused = true; }
    require(synthRefused, "Synthetic activation dataset was not strictly refused");

    // 5. Inspect target layout and verify proxy-only calibration keeps staging disabled.
    QFile tf(targetPath);
    require(tf.open(QIODevice::ReadOnly), "Open target fixture");
    const Model targetModel = readModelOpen(tf, targetPath, {});
    const QString targetSHA = hashSegment(tf, 0, targetModel.fileBytes, nullptr, nullptr, {}, "Hash target");
    const auto layout = inspectTargetSlotLayout(targetModel, layer, slot);
    require(layout.valid && layout.layoutKind == "packed-gate-up" && layout.hidden == H && layout.intermediate == F,
            "Target Qwen3.6 packed layout detection failed");
    const auto proxyActs = readAuthenticActivations(proxyActsPath, targetSHA, H);
    require(proxyActs.captureSource == "token-embedding-proxy" && !proxyActs.precedingTransformerExecuted,
            "Proxy activation provenance mismatch");

    const QJsonObject srcDigests{
        {"kimiCapsuleSHA256", QString(64, 'a')},
        {"kimiManifestSHA256", QString(64, 'b')},
        {"kimiExpertRangeSHA256", kimi.sourceDigest},
        {"kimiAdapterRangeSHA256", QString(64, 'c')}
    };
    const auto proxyFit = fitLocalSwiGLUFromKimi(kimi, downA, normA, upA, H, F, "BF16", proxyActs.calibration, proxyActs.heldOut, 1.25, {});
    const auto proxyReceipt = buildLocalFoldReceipt(srcDigests, proxyActs, targetPath, targetSHA, targetModel, layout, proxyFit, 2.0, "prefix", "", {});
    require(!proxyReceipt["canStage"].toBool() &&
            !proxyReceipt["fidelityGates"].toObject()["targetLayerDomainVerified"].toBool(),
            "Proxy-only calibration must keep canStage=false");
    const QString blockedProxyPath = QDir(tmpDir).filePath("blocked-proxy.safetensors");
    bool threwProxy = false;
    try { (void)buildLocalFoldReceipt(srcDigests, proxyActs, targetPath, targetSHA, targetModel, layout, proxyFit, 2.0, "prefix", blockedProxyPath, {}); }
    catch (const std::exception&) { threwProxy = true; }
    require(threwProxy && !QFileInfo::exists(blockedProxyPath), "Staging must refuse and write no file for token-embedding proxy");

    // 6. Build actual target-layer captured activations with independently held-out examples and verify enforcement.
    auto writeTargetLayerActs = [&](const QString& fileName, int capLayer, const QString& hook,
                                    bool independentFlag, bool overlapId, bool overlapVec) {
        QJsonArray calRows, evalRows;
        auto makeLayerVec = [&](int sampleIdx) {
            QJsonArray arr;
            for (int j = 0; j < H; ++j) {
                const double base = 0.25 * std::sin(double((sampleIdx + 1) * 7 + j * 11) * 0.23);
                const double attn = 0.12 * std::cos(double((sampleIdx + 3) * 5 - j * 3) * 0.31);
                arr << (base + attn);
            }
            return arr;
        };
        for (int i = 0; i < 24; ++i) {
            calRows << QJsonObject{{"exampleId", QString("cal-%1").arg(i)}, {"values", makeLayerVec(i)}};
        }
        for (int i = 0; i < 12; ++i) {
            const QString id = (overlapId && i == 0) ? QString("cal-0") : QString("eval-%1").arg(i);
            const QJsonArray vals = (overlapVec && i == 0) ? makeLayerVec(0) : makeLayerVec(24 + i);
            evalRows << QJsonObject{{"exampleId", id}, {"values", vals}};
        }
        const QJsonObject payload{
            {"schema", "weightlab.authentic-activations/1"},
            {"synthetic", false},
            {"captureSource", "target-layer-forward"},
            {"captureHook", hook},
            {"precedingTransformerExecuted", true},
            {"independentHeldOut", independentFlag},
            {"datasetName", "local-verification-corpus"},
            {"datasetSHA256", capReceipt["datasetSHA256"].toString()},
            {"checkpointSHA256", targetSHA},
            {"layer", capLayer},
            {"hidden", H},
            {"calibration", calRows},
            {"heldOut", evalRows}
        };
        const QString outPath = QDir(tmpDir).filePath(fileName);
        QFile f(outPath);
        require(f.open(QIODevice::WriteOnly | QIODevice::NewOnly), "Write target-layer activations fixture");
        f.write(QJsonDocument(payload).toJson(QJsonDocument::Compact));
        return outPath;
    };

    const QString realActsPath = writeTargetLayerActs("target-layer-activations.json", layer,
                                                      "model.language_model.layers.0.mlp.input", true, false, false);
    const auto acts = readAuthenticActivations(realActsPath, targetSHA, H);
    require(acts.captureSource == "target-layer-forward" && acts.precedingTransformerExecuted &&
            acts.independentHeldOutDeclared && acts.calibrationHeldOutDisjoint && acts.overlapCount == 0,
            "Real target-layer activation provenance verification failed");

    const auto fit = fitLocalSwiGLUFromKimi(kimi, downA, normA, upA, H, F, "BF16", acts.calibration, acts.heldOut, 1.25, {});
    require(!fit.quantOverflow && fit.heldOutRelativeL2 < 0.35 && fit.heldOutCosine > 0.85,
            QString("Local SwiGLU fit accuracy insufficient: relL2=%1 cos=%2").arg(fit.heldOutRelativeL2).arg(fit.heldOutCosine));

    // Verify enforcement of target-layer and independent held-out gates:
    // (1) Unattested held-out split -> canStage == false
    const auto unattestedActs = readAuthenticActivations(
        writeTargetLayerActs("unattested-heldout.json", layer, "model.language_model.layers.0.mlp.input", false, false, false), targetSHA, H);
    const auto unattestedReceipt = buildLocalFoldReceipt(srcDigests, unattestedActs, targetPath, targetSHA, targetModel, layout, fit, 2.0, "prefix", "", {});
    require(!unattestedReceipt["canStage"].toBool() && !unattestedReceipt["fidelityGates"].toObject()["independentHeldOutVerified"].toBool(),
            "Unattested held-out split must block canStage");

    // (2) Overlapping exampleId between calibration and heldOut -> canStage == false
    const auto overlapIdActs = readAuthenticActivations(
        writeTargetLayerActs("overlap-id-heldout.json", layer, "model.language_model.layers.0.mlp.input", true, true, false), targetSHA, H);
    const auto overlapIdReceipt = buildLocalFoldReceipt(srcDigests, overlapIdActs, targetPath, targetSHA, targetModel, layout, fit, 2.0, "prefix", "", {});
    require(!overlapIdReceipt["canStage"].toBool() && !overlapIdReceipt["fidelityGates"].toObject()["independentHeldOutVerified"].toBool(),
            "Overlapping calibration/heldOut exampleId must block canStage");

    // (3) Overlapping activation vector between calibration and heldOut -> canStage == false
    const auto overlapVecActs = readAuthenticActivations(
        writeTargetLayerActs("overlap-vec-heldout.json", layer, "model.language_model.layers.0.mlp.input", true, false, true), targetSHA, H);
    const auto overlapVecReceipt = buildLocalFoldReceipt(srcDigests, overlapVecActs, targetPath, targetSHA, targetModel, layout, fit, 2.0, "prefix", "", {});
    require(!overlapVecReceipt["canStage"].toBool() && !overlapVecReceipt["fidelityGates"].toObject()["independentHeldOutVerified"].toBool(),
            "Overlapping calibration/heldOut vector must block canStage");

    // (4) Wrong target layer -> canStage == false
    const auto wrongLayerActs = readAuthenticActivations(
        writeTargetLayerActs("wrong-layer-acts.json", layer + 1, "model.language_model.layers.1.mlp.input", true, false, false), targetSHA, H);
    const auto wrongLayerReceipt = buildLocalFoldReceipt(srcDigests, wrongLayerActs, targetPath, targetSHA, targetModel, layout, fit, 2.0, "prefix", "", {});
    require(!wrongLayerReceipt["canStage"].toBool() && !wrongLayerReceipt["fidelityGates"].toObject()["targetLayerDomainVerified"].toBool(),
            "Mismatched target layer capture must block canStage");

    // (5) Missing captureHook -> canStage == false
    const auto noHookActs = readAuthenticActivations(
        writeTargetLayerActs("no-hook-acts.json", layer, "", true, false, false), targetSHA, H);
    const auto noHookReceipt = buildLocalFoldReceipt(srcDigests, noHookActs, targetPath, targetSHA, targetModel, layout, fit, 2.0, "prefix", "", {});
    require(!noHookReceipt["canStage"].toBool() && !noHookReceipt["fidelityGates"].toObject()["targetLayerDomainVerified"].toBool(),
            "Missing target-layer captureHook must block canStage");

    // 7. Stage into a new SafeTensors checkpoint using verified real target-layer activations + independent held-out examples.
    const QString stagedPath = QDir(tmpDir).filePath("qwen36-staged-slot2.safetensors");
    const auto receipt = buildLocalFoldReceipt(srcDigests, acts, targetPath, targetSHA, targetModel, layout, fit, 0.35, "prefix", stagedPath, {});
    require(receipt["canStage"].toBool() && receipt["staging"].toObject()["staged"].toBool() &&
            receipt["fidelityGates"].toObject()["targetLayerDomainVerified"].toBool() &&
            receipt["fidelityGates"].toObject()["independentHeldOutVerified"].toBool(),
            "Expected passing real target-layer receipt to stage");
    require(receipt["fidelityGates"].toObject()["globalEquivalenceClaimed"].toBool() == false, "Must never claim global equivalence");

    // Byte-for-byte isolation check: ONLY the two target slot slices changed; header, embed, norm, router, and other slots are bit-identical.
    QFile fOrig(targetPath), fStaged(stagedPath);
    require(fOrig.open(QIODevice::ReadOnly) && fStaged.open(QIODevice::ReadOnly), "Open original and staged");
    const QByteArray bOrig = fOrig.readAll(), bStaged = fStaged.readAll();
    require(bOrig.size() == bStaged.size() && bOrig != bStaged, "Staged checkpoint size or mutation check failed");
    QByteArray expectedStaged = bOrig;
    expectedStaged.replace(int(layout.slices[0].offset), int(layout.slices[0].bytes), fit.gateUpBytes);
    expectedStaged.replace(int(layout.slices[1].offset), int(layout.slices[1].bytes), fit.downBytes);
    require(bStaged == expectedStaged, "Exact byte-range isolation violated in staged SafeTensors checkpoint");
    const Model reloaded = loadModel(stagedPath);
    require(reloaded.format == "SafeTensors" && reloaded.headerHash == targetModel.headerHash && reloaded.tensors.size() == targetModel.tensors.size(),
            "Staged checkpoint failed native SafeTensors reload");

    // 8. Verify remaining refusal gates:
    // (a) Tight threshold -> canStage == false and staging blocked with no output file created.
    const QString blockedPath = QDir(tmpDir).filePath("blocked-threshold.safetensors");
    const auto blockedReceipt = buildLocalFoldReceipt(srcDigests, acts, targetPath, targetSHA, targetModel, layout, fit, 1e-6, "prefix", "", {});
    require(!blockedReceipt["canStage"].toBool(), "canStage must be false when relative L2 exceeds threshold");
    bool threwBlocked = false;
    try { (void)buildLocalFoldReceipt(srcDigests, acts, targetPath, targetSHA, targetModel, layout, fit, 1e-6, "prefix", blockedPath, {}); }
    catch (const std::exception&) { threwBlocked = true; }
    require(threwBlocked && !QFileInfo::exists(blockedPath), "Staging must refuse and write no file when threshold gate fails");

    // (b) Out-of-domain activation -> canStage == false and staging blocked.
    auto oodActs = acts;
    for (double& v : oodActs.heldOut[0]) v *= 50.0;
    const auto oodFit = fitLocalSwiGLUFromKimi(kimi, downA, normA, upA, H, F, "BF16", oodActs.calibration, oodActs.heldOut, 1.05, {});
    const auto oodReceipt = buildLocalFoldReceipt(srcDigests, oodActs, targetPath, targetSHA, targetModel, layout, oodFit, 2.0, "prefix", "", {});
    require(oodFit.outOfDomainCount >= 1 && !oodReceipt["canStage"].toBool(), "Out-of-domain held-out activation must block canStage");

    // (c) Header geometry mismatch (slot out of range) -> canStage == false.
    const auto badLayout = inspectTargetSlotLayout(targetModel, layer, 99);
    const auto badGeomReceipt = buildLocalFoldReceipt(srcDigests, acts, targetPath, targetSHA, targetModel, badLayout, fit, 2.0, "prefix", "", {});
    require(!badLayout.valid && !badGeomReceipt["canStage"].toBool(), "Target SafeTensors geometry mismatch must block canStage");

    return receipt;
}

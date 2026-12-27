// Offline native C++ basis alignment (whitened Ridge and weight-space SVD)
// with coupled SwiGLU Hungarian matching, native target SafeTensors/MOEX export,
// and compact weightlab.basis-alignment/1 artifact emission.

namespace {

using AlignRowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void decodeBytesToRowMatrix(const QByteArray& raw,
                            const QString& dtype,
                            int rows,
                            int cols,
                            AlignRowMatrix& out) {
    const int unit = safeType(dtype).unit;
    require(raw.size() == rows * cols * unit, "Decoded weight byte length mismatch");
    out.resize(rows, cols);
    const auto* ptr = reinterpret_cast<const uchar*>(raw.constData());
    const int total = rows * cols;
    double* dst = out.data();
    for (int i = 0; i < total; ++i) {
        const double v = decode(ptr + i * unit, dtype);
        require(std::isfinite(v), "Non-finite coefficient in expert weight tensor");
        dst[i] = v;
    }
}

QByteArray encodeRowMatrixToDtype(const AlignRowMatrix& mat, const QString& dtype) {
    require(dtype == "BF16" || dtype == "F16" || dtype == "F32",
            "Target export dtype must be BF16, F16, or F32");
    const int unit = (dtype == "F32") ? 4 : 2;
    const Eigen::Index total = mat.size();
    QByteArray out(int(total * unit), Qt::Uninitialized);
    auto* dst = reinterpret_cast<uchar*>(out.data());
    const double* src = mat.data();
    for (Eigen::Index i = 0; i < total; ++i) {
        require(std::isfinite(src[i]), "Non-finite aligned weight cannot be exported");
        const float f = float(src[i]);
        require(std::isfinite(f), "Aligned weight overflowed float32 during export");
        quint32 bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        if (dtype == "F32") {
            qToLittleEndian<quint32>(bits, dst + i * 4);
        } else {
            const quint16 w = (dtype == "BF16") ? bfloatWord(bits) : halfWord(bits);
            qToLittleEndian<quint16>(w, dst + i * 2);
            require(std::isfinite(decode(dst + i * 2, dtype)), "Aligned weight overflowed target dtype");
        }
    }
    return out;
}

struct LoadedSwiGLUExpert {
    SwiGLUWeights weights;
    QString dtype;
    QString fileSHA256;
    QString format;
};

LoadedSwiGLUExpert loadSwiGLUExpertFromFile(const QString& path, const Progress& pg) {
    QFile file(path);
    require(file.open(QIODevice::ReadOnly) && file.size() > 16, readError(path));
    const Model m = readModelOpen(file, path, pg);
    require(m.verifiedArchive || m.derivedOperator || m.alignedExpert || m.format == "SafeTensors",
            "Alignment input must be a verified MOEX archive or SafeTensors file");

    int gateIdx = -1, upIdx = -1, downIdx = -1;
    for (int i = 0; i < m.tensors.size(); ++i) {
        const QString& n = m.tensors[i].name;
        if (n == "gate.weight" || n.endsWith(".gate_proj.weight") || n == "gate_proj.weight") {
            require(gateIdx < 0, "Ambiguous multiple gate tensors in " + path);
            gateIdx = i;
        } else if (n == "up.weight" || n.endsWith(".up_proj.weight") || n == "up_proj.weight") {
            require(upIdx < 0, "Ambiguous multiple up tensors in " + path);
            upIdx = i;
        } else if (n == "down.weight" || n.endsWith(".down_proj.weight") || n == "down_proj.weight") {
            require(downIdx < 0, "Ambiguous multiple down tensors in " + path);
            downIdx = i;
        }
    }
    require(gateIdx >= 0 && upIdx >= 0 && downIdx >= 0,
            "Input file must contain gate, up, and down SwiGLU weight tensors");

    const Tensor& tg = m.tensors[gateIdx];
    const Tensor& tu = m.tensors[upIdx];
    const Tensor& td = m.tensors[downIdx];
    require(tg.shape.size() == 2 && tu.shape.size() == 2 && td.shape.size() == 2,
            "SwiGLU expert tensors must be rank-2 matrices");
    require(tg.dtype == tu.dtype && tg.dtype == td.dtype &&
            (tg.dtype == "BF16" || tg.dtype == "F16" || tg.dtype == "F32"),
            "SwiGLU expert tensors must share float dtype BF16, F16, or F32");

    const int F = int(tg.shape[0]);
    const int H = int(tg.shape[1]);
    require(F > 0 && H > 0 && F <= MAX_ALIGN_DIM && H <= MAX_ALIGN_DIM,
            "Expert tensor dimensions outside [1, 8192]");
    require(int(tu.shape[0]) == F && int(tu.shape[1]) == H &&
            int(td.shape[0]) == H && int(td.shape[1]) == F,
            "Inconsistent SwiGLU gate/up/down shapes");

    LoadedSwiGLUExpert out;
    out.dtype = tg.dtype;
    out.format = m.format;
    out.weights.hidden = H;
    out.weights.intermediate = F;
    decodeBytesToRowMatrix(exact(file, tg.offset, tg.bytes), tg.dtype, F, H, out.weights.gate);
    decodeBytesToRowMatrix(exact(file, tu.offset, tu.bytes), tu.dtype, F, H, out.weights.up);
    decodeBytesToRowMatrix(exact(file, td.offset, td.bytes), td.dtype, H, F, out.weights.down);
    out.fileSHA256 = hashSegment(file, 0, m.fileBytes, nullptr, nullptr, pg, "Hashing alignment input");
    return out;
}

AlignRowMatrix parseJsonMatrix2D(const QJsonValue& val, int expectedCols, const QString& label) {
    require(val.isArray(), label + " must be a 2D JSON array");
    const QJsonArray rows = val.toArray();
    require(!rows.isEmpty(), label + " must contain at least one real activation sample");
    int cols = expectedCols;
    if (cols <= 0) {
        require(rows[0].isArray() && !rows[0].toArray().isEmpty(), label + " row 0 must be non-empty array");
        cols = rows[0].toArray().size();
    }
    require(cols > 0 && cols <= MAX_ALIGN_DIM, label + " width outside [1, 8192]");
    AlignRowMatrix mat(rows.size(), cols);
    for (int r = 0; r < rows.size(); ++r) {
        require(rows[r].isArray(), label + " row must be JSON array");
        const QJsonArray row = rows[r].toArray();
        require(row.size() == cols, label + " row width mismatch");
        for (int c = 0; c < cols; ++c) {
            require(row[c].isDouble(), label + " entry must be numeric");
            const double v = row[c].toDouble();
            require(std::isfinite(v), label + " contains non-finite value");
            mat(r, c) = v;
        }
    }
    return mat;
}

struct LoadedCalibrationActivations {
    AlignRowMatrix hSrc;
    AlignRowMatrix hTgt;
    QVector<Eigen::VectorXd> probes;
    QString srcSHA256;
    QString tgtSHA256;
    QString fileSHA256;
};

LoadedCalibrationActivations loadCalibrationActivations(const QString& path,
                                                        int expectedSrcHidden,
                                                        int expectedTgtHidden) {
    QFile f(path);
    require(f.open(QIODevice::ReadOnly) && f.size() > 2 && U64(f.size()) <= 256 * MiB,
            "Cannot open calibration activations JSON (limit 256 MiB): " + path);
    const QByteArray raw = f.readAll();
    const QJsonObject obj = object(raw);
    require(obj.contains("src") && obj.contains("tgt"),
            "Calibration activations JSON must contain 'src' and 'tgt' 2D arrays");

    LoadedCalibrationActivations out;
    out.fileSHA256 = digest(raw);
    out.hSrc = parseJsonMatrix2D(obj["src"], expectedSrcHidden, "src activations");
    out.hTgt = parseJsonMatrix2D(obj["tgt"], expectedTgtHidden, "tgt activations");
    require(out.hSrc.rows() == out.hTgt.rows(),
            "Source and target activation matrices must have identical sample counts");
    require(out.hSrc.squaredNorm() > 0.0 && out.hTgt.squaredNorm() > 0.0,
            "Calibration activations must contain non-zero signal energy in both source and target");

    // Hash canonical FP64 little-endian payloads for provenance.
    auto hashMat = [](const AlignRowMatrix& m) {
        QByteArray b(int(m.size() * 8), Qt::Uninitialized);
        auto* p = reinterpret_cast<uchar*>(b.data());
        for (Eigen::Index i = 0; i < m.size(); ++i) {
            quint64 bits = 0;
            std::memcpy(&bits, &m.data()[i], sizeof(bits));
            qToLittleEndian<quint64>(bits, p + i * 8);
        }
        return digest(b);
    };
    out.srcSHA256 = hashMat(out.hSrc);
    out.tgtSHA256 = hashMat(out.hTgt);

    if (obj.contains("probes") && obj["probes"].isArray()) {
        const AlignRowMatrix pMat = parseJsonMatrix2D(obj["probes"], out.hTgt.cols(), "probes");
        out.probes.reserve(int(pMat.rows()));
        for (Eigen::Index r = 0; r < pMat.rows(); ++r) {
            out.probes.push_back(pMat.row(r).transpose());
        }
    }
    return out;
}

QVector<Eigen::VectorXd> loadProbeVectorsFile(const QString& path, int expectedHidden) {
    QFile f(path);
    require(f.open(QIODevice::ReadOnly) && f.size() > 2 && U64(f.size()) <= 64 * MiB,
            "Cannot open probe vectors JSON: " + path);
    const QJsonObject obj = object(f.readAll());
    QJsonValue arrVal;
    if (obj.contains("vectors")) arrVal = obj["vectors"];
    else if (obj.contains("probes")) arrVal = obj["probes"];
    else throw Error("Probe vectors JSON must contain 'vectors' or 'probes'");
    require(arrVal.isArray(), "Probe vectors must be an array");
    const QJsonArray arr = arrVal.toArray();
    QVector<Eigen::VectorXd> out;
    out.reserve(arr.size());
    for (const auto& item : arr) {
        QJsonArray coords;
        if (item.isArray()) {
            coords = item.toArray();
        } else if (item.isObject() && item.toObject()["values"].isArray()) {
            coords = item.toObject()["values"].toArray();
        } else {
            throw Error("Each probe vector must be a numeric array or object with 'values'");
        }
        require(coords.size() == expectedHidden, "Probe vector width does not match target hidden dimension");
        Eigen::VectorXd v(expectedHidden);
        for (int i = 0; i < expectedHidden; ++i) {
            require(coords[i].isDouble(), "Probe coordinate must be numeric");
            v(i) = coords[i].toDouble();
            require(std::isfinite(v(i)), "Probe coordinate must be finite");
        }
        out.push_back(std::move(v));
    }
    return out;
}

QJsonObject writeNativeAlignedExpert(const SwiGLUWeights& aligned,
                                     const QString& targetDtype,
                                     const QString& outPath,
                                     const QString& modeStr,
                                     const QString& basisCorrespondence,
                                     const Progress& pg) {
    require(!outPath.isEmpty() && !entryPresent(outPath),
            "Choose a new output expert path; no overwrite: " + outPath);
    const bool writeMoex = outPath.endsWith(".moex", Qt::CaseInsensitive);
    const bool writeSafe = outPath.endsWith(".safetensors", Qt::CaseInsensitive);
    require(writeSafe || writeMoex,
            "Exported target expert path must end with .safetensors or .moex");

    const QByteArray gateBytes = encodeRowMatrixToDtype(aligned.gate, targetDtype);
    const QByteArray upBytes = encodeRowMatrixToDtype(aligned.up, targetDtype);
    const QByteArray downBytes = encodeRowMatrixToDtype(aligned.down, targetDtype);
    const QString gateSha = digest(gateBytes);
    const QString upSha = digest(upBytes);
    const QString downSha = digest(downBytes);

    const QJsonArray gateShape{aligned.intermediate, aligned.hidden};
    const QJsonArray downShape{aligned.hidden, aligned.intermediate};

    QTemporaryFile stage(QFileInfo(outPath).absolutePath() + "/.weightlab-aligned-XXXXXX");
    require(stage.open(), "Cannot create staging file for aligned expert");

    if (writeSafe) {
        const QJsonObject meta{
            {"weightlab.alignment_schema", "weightlab.basis-alignment/1"},
            {"weightlab.alignment_mode", modeStr},
            {"weightlab.basis_correspondence", basisCorrespondence},
            {"weightlab.runtime_wrapper", "none"}
        };
        const U64 off0 = 0;
        const U64 off1 = U64(gateBytes.size());
        const U64 off2 = off1 + U64(upBytes.size());
        const U64 off3 = off2 + U64(downBytes.size());
        QVector<QPair<QString, QByteArray>> hdrPairs{
            {"__metadata__", QJsonDocument(meta).toJson(QJsonDocument::Compact)},
            {"gate.weight", QJsonDocument(QJsonObject{
                {"dtype", targetDtype}, {"shape", gateShape},
                {"data_offsets", QJsonArray{double(off0), double(off1)}}}).toJson(QJsonDocument::Compact)},
            {"up.weight", QJsonDocument(QJsonObject{
                {"dtype", targetDtype}, {"shape", gateShape},
                {"data_offsets", QJsonArray{double(off1), double(off2)}}}).toJson(QJsonDocument::Compact)},
            {"down.weight", QJsonDocument(QJsonObject{
                {"dtype", targetDtype}, {"shape", downShape},
                {"data_offsets", QJsonArray{double(off2), double(off3)}}}).toJson(QJsonDocument::Compact)}
        };
        QByteArray hdr = ordered(hdrPairs);
        while (hdr.size() % 8) hdr.append(' ');
        QByteArray lenPrefix(8, '\0');
        qToLittleEndian<quint64>(quint64(hdr.size()), reinterpret_cast<uchar*>(lenPrefix.data()));
        require(stage.write(lenPrefix) == 8 && stage.write(hdr) == hdr.size(),
                "Cannot write SafeTensors header");
        require(stage.write(gateBytes) == gateBytes.size() &&
                stage.write(upBytes) == upBytes.size() &&
                stage.write(downBytes) == downBytes.size(),
                "Cannot write SafeTensors payload");
    } else {
        // MOEX v7 aligned SwiGLU expert capsule (matches readAlignedMoexModel contract)
        QJsonArray chunks;
        U64 off = 0;
        auto addChunk = [&](const QString& role, const QByteArray& bytes, const QJsonArray& sh, const QString& sha) {
            chunks << QJsonObject{
                {"role", role}, {"dtype", targetDtype}, {"offset", double(off)},
                {"length", bytes.size()}, {"shape", sh}, {"sha256", sha}
            };
            off += U64(bytes.size());
        };
        addChunk("gate.weight", gateBytes, gateShape, gateSha);
        addChunk("up.weight", upBytes, gateShape, upSha);
        addChunk("down.weight", downBytes, downShape, downSha);
        const QJsonObject manifest{
            {"schema", "weightlab.moex/7"},
            {"profile", AlignedExpertProfile},
            {"alignmentMode", modeStr},
            {"basisCorrespondence", basisCorrespondence},
            {"receiver", QJsonObject{{"hidden", aligned.hidden}, {"intermediate", aligned.intermediate}, {"dtype", targetDtype}}},
            {"chunks", chunks},
            {"canStage", false},
            {"router", "not included"},
            {"runtimeWrapperRequired", false},
            {"training", false}
        };
        const QByteArray json = QJsonDocument(manifest).toJson(QJsonDocument::Compact);
        QByteArray prefix(64, '\0');
        std::memcpy(prefix.data(), "MOEX\x07", 5);
        qToLittleEndian<quint32>(quint32(json.size()), reinterpret_cast<uchar*>(prefix.data() + 8));
        std::memcpy(prefix.data() + 12, rawHash(json).constData(), 32);
        require(stage.write(prefix) == prefix.size() && stage.write(json) == json.size() &&
                stage.write(gateBytes) == gateBytes.size() &&
                stage.write(upBytes) == upBytes.size() &&
                stage.write(downBytes) == downBytes.size(),
                "Cannot write MOEX v7 aligned expert");
    }

    require(stage.flush(), "Failed to flush aligned expert stage");
    const QString tmpPath = stage.fileName();
    stage.close();

    // Readback verification before atomic commit
    const Model verified = loadModel(tmpPath, pg);
    require(verified.tensors.size() == 3, "Aligned expert readback tensor count mismatch");
    if (writeMoex) {
        require(verified.alignedExpert && verified.format == "MOEX v7",
                "MOEX v7 aligned expert readback contract mismatch");
    }
    const QString fileSha = hashFile(tmpPath, pg);
    require(!entryPresent(outPath) && stage.rename(outPath),
            "Output path appeared or commit failed; no overwrite");
    stage.setAutoRemove(false);

    return QJsonObject{
        {"format", writeSafe ? "SafeTensors" : "MOEX v7"},
        {"dtype", targetDtype},
        {"path", QFileInfo(outPath).fileName()},
        {"fileSHA256", fileSha},
        {"bytes", double(verified.fileBytes)},
        {"gateSHA256", gateSha},
        {"upSHA256", upSha},
        {"downSHA256", downSha},
        {"shapes", QJsonObject{
            {"gate.weight", gateShape},
            {"up.weight", gateShape},
            {"down.weight", downShape}
        }},
        {"runtimeWrapperRequired", false}
    };
}

QString writeJsonArtifactAtomic(const QJsonObject& obj, const QString& outPath) {
    require(!outPath.isEmpty() && !entryPresent(outPath),
            "Choose a new artifact JSON path; no overwrite: " + outPath);
    const QByteArray bytes = QJsonDocument(obj).toJson(QJsonDocument::Compact);
    QTemporaryFile stage(QFileInfo(outPath).absolutePath() + "/.weightlab-artifact-XXXXXX");
    require(stage.open() && stage.write(bytes) == bytes.size() && stage.flush(),
            "Cannot write alignment artifact stage");
    stage.close();
    require(!entryPresent(outPath) && stage.rename(outPath),
            "Artifact path appeared or commit failed; no overwrite");
    stage.setAutoRemove(false);
    return digest(bytes);
}

void decodeKimiMxfp4MatrixToEigen(const KimiStoredMatrix& m, AlignRowMatrix& out) {
    require(m.rows > 0 && m.cols > 0 && m.cols % 32 == 0, "Invalid Kimi MXFP4 matrix geometry");
    constexpr double kLut[16]{0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    out.resize(m.rows, m.cols);
    const auto* packed = reinterpret_cast<const uchar*>(m.packed.constData());
    const auto* scales = reinterpret_cast<const uchar*>(m.scales.constData());
    const int groups = m.cols / 32;
    const int halfCols = m.cols / 2;
    for (int r = 0; r < m.rows; ++r) {
        double* rowPtr = out.data() + Eigen::Index(r) * Eigen::Index(m.cols);
        for (int g = 0; g < groups; ++g) {
            const int e = scales[r * groups + g];
            require(e != 255, "Reserved MXFP4 scale exponent in Kimi weight matrix");
            const double scale = std::ldexp(1.0, e - 127);
            const int colBase = g * 32;
            const int byteBase = r * halfCols + g * 16;
            for (int b = 0; b < 16; ++b) {
                const int byteVal = packed[byteBase + b];
                rowPtr[colBase + 2 * b] = kLut[byteVal & 15] * scale;
                rowPtr[colBase + 2 * b + 1] = kLut[(byteVal >> 4) & 15] * scale;
            }
        }
    }
    require(out.allFinite(), "Decoded Kimi MXFP4 matrix contains non-finite values");
}

void decodeBF16PlaneToEigen(const KimiAdapterPlane& p, AlignRowMatrix& out) {
    require(p.dims.size() == 2, "Expected rank-2 BF16 plane");
    const int rows = int(p.dims[0]);
    const int cols = int(p.dims[1]);
    require(p.bytes.size() == rows * cols * 2, "BF16 plane byte size mismatch");
    out.resize(rows, cols);
    const auto* ptr = reinterpret_cast<const uchar*>(p.bytes.constData());
    const Eigen::Index total = Eigen::Index(rows) * Eigen::Index(cols);
    double* dst = out.data();
    for (Eigen::Index i = 0; i < total; ++i) {
        dst[i] = kimiBF16Word(ptr + i * 2);
        require(std::isfinite(dst[i]), "Non-finite BF16 plane value");
    }
}

} // namespace

QJsonObject alignExpertOffline(const QString& sourcePath,
                               const QString& targetPath,
                               const QString& outExpertPath,
                               const QString& outArtifactPath,
                               const QString& modeName,
                               const QString& activationsPath,
                               double lambda,
                               int maxRank,
                               const QString& dtypeOverride,
                               const QString& probesPath,
                               const Progress& pg) {
    AlignmentOptions opts;
    if (modeName == "whitened-ridge" || modeName == "whitened_ridge") {
        opts.mode = AlignmentMode::WhitenedRidge;
    } else if (modeName == "weight-svd" || modeName == "weight_space_svd") {
        opts.mode = AlignmentMode::WeightSpaceSvd;
    } else {
        throw Error("Unsupported alignment mode (use whitened-ridge or weight-svd): " + modeName);
    }
    opts.lambda = lambda;
    opts.maxRank = maxRank;

    const auto src = loadSwiGLUExpertFromFile(sourcePath, pg);
    const auto tgt = loadSwiGLUExpertFromFile(targetPath, pg);
    const QString exportDtype = dtypeOverride.isEmpty() ? tgt.dtype : dtypeOverride.toUpper();

    BasisAlignmentOperator op;
    QVector<Eigen::VectorXd> probes;
    if (opts.mode == AlignmentMode::WhitenedRidge) {
        require(!activationsPath.isEmpty(),
                "whitened-ridge mode requires real calibration activations via --activations (synthetic generation is prohibited)");
        const auto act = loadCalibrationActivations(activationsPath, src.weights.hidden, tgt.weights.hidden);
        op = fitWhitenedRidgeAlignment(act.hSrc, act.hTgt, opts, act.srcSHA256, act.tgtSHA256);
        probes = act.probes;
    } else {
        op = fitWeightSpaceSvdAlignment(src.weights, tgt.weights, opts);
    }

    if (!probesPath.isEmpty()) {
        probes = loadProbeVectorsFile(probesPath, tgt.weights.hidden);
    }

    const AlignedExpertResult aligned = applyAlignmentAndMatchNeurons(src.weights, tgt.weights, op, opts.maxExactHungarian);

    ProbeComparisonMetrics metrics;
    bool hasMetrics = false;
    if (!probes.isEmpty()) {
        const SwiGLUWeights baseline = unalignedPrefixSliceExpert(src.weights, tgt.weights.hidden, tgt.weights.intermediate);
        metrics = evaluateAlignmentProbes(aligned.aligned, baseline, tgt.weights, probes);
        hasMetrics = true;
    }

    const QString modeStr = (opts.mode == AlignmentMode::WhitenedRidge)
        ? QStringLiteral("whitened_ridge") : QStringLiteral("weight_space_svd");
    const QJsonObject exported = writeNativeAlignedExpert(
        aligned.aligned, exportDtype, outExpertPath, modeStr, op.basisCorrespondence, pg);
    const QJsonObject artifact = buildBasisAlignmentArtifact(
        op, aligned, opts, hasMetrics ? &metrics : nullptr, exported);
    const QString artifactSha = writeJsonArtifactAtomic(artifact, outArtifactPath);

    QJsonObject receipt{
        {"schema", "weightlab.align-expert-receipt/1"},
        {"mode", modeStr},
        {"basisCorrespondence", op.basisCorrespondence},
        {"calibrated", op.calibrated},
        {"sourceSHA256", src.fileSHA256},
        {"targetSHA256", tgt.fileSHA256},
        {"srcHidden", src.weights.hidden},
        {"srcIntermediate", src.weights.intermediate},
        {"tgtHidden", tgt.weights.hidden},
        {"tgtIntermediate", tgt.weights.intermediate},
        {"rank", op.rank},
        {"outputRank", op.outputRank > 0 ? op.outputRank : op.rank},
        {"inputRank", op.inputRank > 0 ? op.inputRank : op.rank},
        {"neuronMatching", artifact["neuronMatching"]},
        {"exportedTarget", exported},
        {"artifactPath", QFileInfo(outArtifactPath).fileName()},
        {"artifactSHA256", artifactSha},
        {"runtimeWrapperRequired", false},
        {"training", false}
    };
    if (artifact.contains("rankIsLowerBound")) {
        receipt["rankIsLowerBound"] = artifact["rankIsLowerBound"];
        receipt["rankProbeCap"] = artifact["rankProbeCap"];
    }
    if (artifact.contains("ridge")) receipt["ridge"] = artifact["ridge"];
    if (artifact.contains("verification")) receipt["verification"] = artifact["verification"];
    return receipt;
}

QJsonObject alignKimiQwen36Offline(const QString& capsulePath,
                                   const QString& indexPath,
                                   const QString& configPath,
                                   const QString& headerPath,
                                   const QString& adaptersPath,
                                   const QString& qwenDir,
                                   const QString& outExpertPath,
                                   const QString& outArtifactPath,
                                   const QString& modeName,
                                   const QString& activationsPath,
                                   double lambda,
                                   int maxRank,
                                   const QString& probesPath,
                                   const Progress& pg) {
    AlignmentOptions opts;
    if (modeName == "whitened-ridge" || modeName == "whitened_ridge") {
        opts.mode = AlignmentMode::WhitenedRidge;
    } else if (modeName == "weight-svd" || modeName == "weight_space_svd") {
        opts.mode = AlignmentMode::WeightSpaceSvd;
    } else {
        throw Error("Unsupported alignment mode (use whitened-ridge or weight-svd): " + modeName);
    }
    opts.lambda = lambda;
    opts.maxRank = maxRank;

    // Authenticate Kimi K3.1 Pro capsule + adapters and Qwen3.6-35B-A3B pinned ranges.
    const auto kimi = captureKimiCapsule(capsulePath, {}, pg);
    const auto cat = readCatalog(indexPath, pg);
    const auto adapters = readPinnedKimiAdapters(cat, readKimiMetadata(cat, configPath, headerPath), adaptersPath, pg);
    require(adapters.indexHash == kimi.region.indexDigest &&
            adapters.configHash == kimi.region.configDigest &&
            adapters.headerHash == kimi.region.headerDigest,
            "Kimi original metadata does not match");
    const auto qwen = captureQwen36(qwenDir, pg);

    // Decode Qwen3.6 target expert [H=2048, F=512] BF16 -> FP64.
    SwiGLUWeights tgt;
    tgt.hidden = 2048;
    tgt.intermediate = 512;
    decodeBF16PlaneToEigen(qwen.gate, tgt.gate);
    decodeBF16PlaneToEigen(qwen.up, tgt.up);
    decodeBF16PlaneToEigen(qwen.down, tgt.down);

    // Decode Kimi latent weights w1/w3 [3072, 3584] and w2 [3584, 3072].
    SwiGLUWeights srcLatent;
    srcLatent.hidden = 3584;
    srcLatent.intermediate = 3072;
    decodeKimiMxfp4MatrixToEigen(kimi.region.matrix[0], srcLatent.gate);
    decodeKimiMxfp4MatrixToEigen(kimi.region.matrix[2], srcLatent.up);
    decodeKimiMxfp4MatrixToEigen(kimi.region.matrix[1], srcLatent.down);

    // Determine whether to align from Kimi residual space (H=7168) or latent space (L=3584).
    bool useResidual7168 = false;
    LoadedCalibrationActivations act;
    if (opts.mode == AlignmentMode::WhitenedRidge) {
        require(!activationsPath.isEmpty(),
                "whitened-ridge mode requires real calibration activations via --activations (synthetic generation is prohibited)");
        act = loadCalibrationActivations(activationsPath, 0, 2048);
        require(act.hSrc.cols() == 7168 || act.hSrc.cols() == 3584,
                "Kimi source activations must have width 7168 (residual) or 3584 (latent)");
        useResidual7168 = (act.hSrc.cols() == 7168);
    }

    SwiGLUWeights src = srcLatent;
    if (useResidual7168) {
        AlignRowMatrix downAdapter, upAdapter;
        decodeBF16PlaneToEigen(adapters.parts[0], downAdapter); // [3584 x 7168]
        decodeBF16PlaneToEigen(adapters.parts[2], upAdapter);   // [7168 x 3584]
        src.hidden = 7168;
        src.intermediate = 3072;
        src.gate = srcLatent.gate * downAdapter;
        src.up = srcLatent.up * downAdapter;
        src.down = upAdapter * srcLatent.down;
    }

    BasisAlignmentOperator op;
    QVector<Eigen::VectorXd> probes;
    if (opts.mode == AlignmentMode::WhitenedRidge) {
        op = fitWhitenedRidgeAlignment(act.hSrc, act.hTgt, opts, act.srcSHA256, act.tgtSHA256);
        probes = act.probes;
    } else {
        op = fitWeightSpaceSvdAlignment(src, tgt, opts);
    }

    if (!probesPath.isEmpty()) {
        probes = loadProbeVectorsFile(probesPath, 2048);
    }

    const AlignedExpertResult aligned = applyAlignmentAndMatchNeurons(src, tgt, op, opts.maxExactHungarian);

    ProbeComparisonMetrics metrics;
    bool hasMetrics = false;
    if (!probes.isEmpty()) {
        const SwiGLUWeights baseline = unalignedPrefixSliceExpert(src, 2048, 512);
        metrics = evaluateAlignmentProbes(aligned.aligned, baseline, tgt, probes);
        hasMetrics = true;
    }

    const QString modeStr = (opts.mode == AlignmentMode::WhitenedRidge)
        ? QStringLiteral("whitened_ridge") : QStringLiteral("weight_space_svd");
    const QJsonObject exported = writeNativeAlignedExpert(
        aligned.aligned, QStringLiteral("BF16"), outExpertPath, modeStr, op.basisCorrespondence, pg);
    const QJsonObject artifact = buildBasisAlignmentArtifact(
        op, aligned, opts, hasMetrics ? &metrics : nullptr, exported);
    const QString artifactSha = writeJsonArtifactAtomic(artifact, outArtifactPath);

    QJsonObject receipt{
        {"schema", "weightlab.kimi-qwen36-alignment/1"},
        {"mode", modeStr},
        {"basisCorrespondence", op.basisCorrespondence},
        {"calibrated", op.calibrated},
        {"sourceCapsuleSHA256", kimi.fileSHA},
        {"adapterRangeSHA256", adapters.sourceHash},
        {"receiverEvidence", qwen.receipt},
        {"srcHidden", src.hidden},
        {"srcIntermediate", src.intermediate},
        {"tgtHidden", 2048},
        {"tgtIntermediate", 512},
        {"rank", op.rank},
        {"outputRank", op.outputRank > 0 ? op.outputRank : op.rank},
        {"inputRank", op.inputRank > 0 ? op.inputRank : op.rank},
        {"neuronMatching", artifact["neuronMatching"]},
        {"exportedTarget", exported},
        {"artifactPath", QFileInfo(outArtifactPath).fileName()},
        {"artifactSHA256", artifactSha},
        {"runtimeWrapperRequired", false},
        {"training", false}
    };
    if (artifact.contains("rankIsLowerBound")) {
        receipt["rankIsLowerBound"] = artifact["rankIsLowerBound"];
        receipt["rankProbeCap"] = artifact["rankProbeCap"];
    }
    if (artifact.contains("ridge")) receipt["ridge"] = artifact["ridge"];
    if (artifact.contains("verification")) receipt["verification"] = artifact["verification"];
    return receipt;
}

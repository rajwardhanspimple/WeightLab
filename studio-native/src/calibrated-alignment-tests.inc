void verifyCalibratedAlignment(const QDir& fixtures, const QString& tmp) {
    // 1. Scalable Procrustes at full Kimi-to-Qwen3.6 dimensions: 7168->2048 and 3584->2048.
    auto runLargeProcrustes = [](int dSrc, int dTgt, int tokens) {
        std::vector<double> Ttrue(size_t(dSrc) * dTgt, 0.0);
        const int pairCount = std::min(dTgt, dSrc - dTgt);
        for (int j = 0; j < dTgt; ++j) {
            if (j < pairCount) {
                double theta = 0.25 + double(j % 17) * 0.07;
                Ttrue[size_t(j) * dTgt + j] = std::cos(theta);
                Ttrue[size_t(dTgt + j) * dTgt + j] = std::sin(theta);
            } else {
                Ttrue[size_t(j) * dTgt + j] = 1.0;
            }
        }
        std::vector<double> srcAct(size_t(tokens) * dSrc, 0.0);
        std::vector<double> tgtAct(size_t(tokens) * dTgt, 0.0);
        quint32 state = quint32(dSrc * 31 + dTgt * 17 + 42);
        auto nextRand = [&]() -> double {
            state = state * 1664525u + 1013904223u;
            return (double(state) / 4294967296.0) * 2.0 - 1.0;
        };
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < dTgt; ++j) {
                double z = nextRand();
                if (j < pairCount) {
                    srcAct[size_t(t) * dSrc + j] += z * Ttrue[size_t(j) * dTgt + j];
                    srcAct[size_t(t) * dSrc + (dTgt + j)] += z * Ttrue[size_t(dTgt + j) * dTgt + j];
                } else {
                    srcAct[size_t(t) * dSrc + j] += z;
                }
                tgtAct[size_t(t) * dTgt + j] = z;
            }
        }
        auto fit = calibrated::solveRectangularProcrustes(srcAct, tgtAct, tokens, dSrc, dTgt, "orthogonal");
        assertTest(fit.orthogonalityError < 1e-6,
                   QString("Procrustes %1x%2 orthogonalityError too high: %3").arg(dSrc).arg(dTgt).arg(fit.orthogonalityError));
        assertTest(fit.residual < 1e-5,
                   QString("Procrustes %1x%2 residual too high: %3").arg(dSrc).arg(dTgt).arg(fit.residual));
    };
    runLargeProcrustes(7168, 2048, 24);
    runLargeProcrustes(3584, 2048, 24);

    // 2. End-to-end calibrated coordinate projection (rotated basis + permuted SwiGLU neurons):
    //    source h=16, f=16 -> receiver h=8, f=8.
    const int dSrc = 16, dTgt = 8, fSrc = 16, fTgt = 8;
    // Semi-orthogonal basis map T_true [16 x 8] (Givens rotations mixing even & odd coordinates).
    std::vector<double> Ttrue(size_t(dSrc) * dTgt, 0.0);
    for (int j = 0; j < dTgt; ++j) {
        double theta = 0.6 + 0.13 * j;
        Ttrue[size_t(2 * j) * dTgt + j] = std::cos(theta);
        Ttrue[size_t(2 * j + 1) * dTgt + j] = std::sin(theta);
    }

    // Receiver expert weights [8 x 8]
    std::vector<double> rGate(fTgt * dTgt, 0.0), rUp(fTgt * dTgt, 0.0), rDown(dTgt * fTgt, 0.0);
    for (int i = 0; i < fTgt; ++i) {
        for (int j = 0; j < dTgt; ++j) {
            rGate[size_t(i) * dTgt + j] = 0.25 * std::sin((i + 1) * 1.3 + (j + 1) * 0.7);
            rUp[size_t(i) * dTgt + j] = 0.25 * std::cos((i + 1) * 0.9 - (j + 1) * 1.1);
            rDown[size_t(j) * fTgt + i] = 0.25 * std::sin((i + 2) * 0.5 + (j + 1) * 1.7);
        }
    }

    // Embed receiver expert into source expert [16 x 16] with rotated basis Ttrue^T AND permuted neuron slots
    // (placed in high/non-prefix slots so raw prefix/even/odd slicing completely misses them!).
    const QVector<int> perm{13, 10, 15, 9, 12, 14, 11, 8};
    auto TtrueT = calibrated::transposeDense(Ttrue, dSrc, dTgt); // [8 x 16]
    auto gRot = calibrated::mulDense(rGate, fTgt, dTgt, TtrueT, dSrc); // [8 x 16]
    auto uRot = calibrated::mulDense(rUp, fTgt, dTgt, TtrueT, dSrc);   // [8 x 16]
    auto dRot = calibrated::mulDense(Ttrue, dSrc, dTgt, rDown, fTgt);  // [16 x 8]

    std::vector<double> sGate(fSrc * dSrc, 0.0), sUp(fSrc * dSrc, 0.0), sDown(dSrc * fSrc, 0.0);
    // Fill distractors in slots 0..7 with small orthogonal-ish noise
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < dSrc; ++j) {
            sGate[size_t(i) * dSrc + j] = 0.03 * std::cos((i + 3) * 2.1 + j);
            sUp[size_t(i) * dSrc + j] = 0.03 * std::sin((i + 5) * 1.7 - j);
            sDown[size_t(j) * fSrc + i] = 0.03 * std::cos((i + 1) * 1.1 + j * 0.6);
        }
    }
    for (int t = 0; t < fTgt; ++t) {
        int sSlot = perm[t];
        for (int j = 0; j < dSrc; ++j) {
            sGate[size_t(sSlot) * dSrc + j] = gRot[size_t(t) * dSrc + j];
            sUp[size_t(sSlot) * dSrc + j] = uRot[size_t(t) * dSrc + j];
            sDown[size_t(j) * fSrc + sSlot] = dRot[size_t(j) * fTgt + t];
        }
    }

    auto writeExpertMoex = [&](const QString& name, int h, int f, const QString& dtype,
                               const std::vector<double>& g, const std::vector<double>& u, const std::vector<double>& d) {
        auto b = readBinding(fixtures.filePath("small.binding.json"));
        auto m = b.source;
        m["checkpoint"] = "synthetic/calibrated-" + name;
        m["revision"] = "calibrated-test-v1";
        m["hidden"] = h;
        m["intermediate"] = f;
        m["precision"] = dtype;
        QJsonObject header;
        QByteArray bytes;
        auto addT = [&](const QString& key, const QString& dt, int rows, int cols, const QByteArray& raw) {
            int start = bytes.size();
            bytes += raw;
            header[key] = QJsonObject{{"dtype", dt}, {"shape", QJsonArray{rows, cols}}, {"data_offsets", QJsonArray{start, bytes.size()}}};
        };
        addT("model.layers.0.mlp.gate.weight", "F32", 6, h, QByteArray(6 * h * 4, 0));
        QByteArray gRaw = calibrated::encodeFloatBuffer(g, dtype);
        QByteArray uRaw = calibrated::encodeFloatBuffer(u, dtype);
        QByteArray dRaw = calibrated::encodeFloatBuffer(d, dtype);
        for (int e = 0; e < 6; ++e) {
            addT(QString("model.layers.0.mlp.experts.%1.gate_proj.weight").arg(e), dtype, f, h, gRaw);
            addT(QString("model.layers.0.mlp.experts.%1.up_proj.weight").arg(e), dtype, f, h, uRaw);
            addT(QString("model.layers.0.mlp.experts.%1.down_proj.weight").arg(e), dtype, h, f, dRaw);
        }
        auto desc = QJsonDocument(header).toJson(QJsonDocument::Compact);
        QByteArray prefix(8, 0);
        qToLittleEndian<quint64>(desc.size(), reinterpret_cast<uchar*>(prefix.data()));
        QString file = QDir(tmp).filePath("cal-" + name + ".safetensors");
        QString bindPath = file + ".json";
        QString archive = file + ".moex";
        putNew(file, prefix + desc + bytes);
        m["sha256"] = hashFile(file);
        putNew(bindPath, QJsonDocument(m).toJson());
        exportExpertMoex(loadModel(file), readBinding(bindPath), 0, archive);
        return archive;
    };

    auto srcMoex = writeExpertMoex("src", dSrc, fSrc, "F32", sGate, sUp, sDown);
    auto tgtMoex = writeExpertMoex("tgt", dTgt, fTgt, "F32", rGate, rUp, rDown);

    // Create full-rank paired calibration JSON: H_tgt = H_src @ Ttrue (with H_src lying in span(Ttrue)).
    QJsonArray srcRows, tgtRows;
    quint32 calState = 1337u;
    auto calRand = [&]() -> double {
        calState = calState * 1664525u + 1013904223u;
        return (double(calState) / 4294967296.0) * 2.0 - 1.0;
    };
    for (int tok = 0; tok < 32; ++tok) {
        std::vector<double> z(dTgt, 0.0);
        QJsonArray tRow;
        for (int j = 0; j < dTgt; ++j) {
            z[j] = calRand();
            tRow << z[j];
        }
        QJsonArray sRow;
        for (int i = 0; i < dSrc; ++i) {
            double acc = 0.0;
            for (int j = 0; j < dTgt; ++j) acc += Ttrue[size_t(i) * dTgt + j] * z[j];
            sRow << acc;
        }
        srcRows << sRow;
        tgtRows << tRow;
    }
    QJsonObject calJson{
        {"schema", "weightlab.byot-telemetry/1"},
        {"pairedActivations", QJsonObject{
            {"tensorName", "layers.0.mlp"},
            {"calibrationDataset", "synthetic-rotated-swiglu-control"},
            {"sourceCheckpoint", "synthetic/calibrated-src"},
            {"targetCheckpoint", "synthetic/calibrated-tgt"},
            {"sourceSamples", srcRows},
            {"targetSamples", tgtRows},
        }},
    };
    QString calPath = QDir(tmp).filePath("paired-calibration.json");
    putNew(calPath, QJsonDocument(calJson).toJson(QJsonDocument::Compact));

    QString nativeExportPath = QDir(tmp).filePath("calibrated-target-expert.safetensors");
    auto res = compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, calPath, nativeExportPath);

    assertTest(res["basisCorrespondence"].isObject(), "Calibrated study must emit verified basisCorrespondence object");
    auto bc = res["basisCorrespondence"].toObject();
    assertTest(bc["status"] == "calibrated" && bc["method"] == "calibrated_procrustes_hungarian", "Calibrated basisCorrespondence method");
    assertTest(bc["coupledSwiGLUPermutation"] == true && bc["matchedNeurons"].toInt() == fTgt, "Coupled SwiGLU Hungarian matched all target neurons");
    assertTest(bc["orthogonalityError"].toDouble() < 1e-6, "Calibrated semi-orthogonality error < 1e-6");
    assertTest(!bc["calibrationFileSHA256"].toString().isEmpty() && !bc["gateSHA256"].toString().isEmpty(), "Calibrated receipt includes SHA-256 hashes");

    auto vecs = res["vectors"].toArray();
    assertTest(vecs.size() >= 2, "Calibrated coordinate projection produced probe vectors");
    // Vector 1 is non-zero probe; calibrated must vastly outperform unaligned evenCrop & oddCrop.
    auto deltas = vecs[1].toObject()["deltas"].toObject();
    double calRel = deltas["calibratedVsReceiver"].toObject()["relativeL2"].toDouble();
    double calCos = deltas["calibratedVsReceiver"].toObject()["cosine"].toDouble();
    double evenRel = deltas["evenCropVsReceiver"].toObject()["relativeL2"].toDouble();
    double oddRel = deltas["oddCropVsReceiver"].toObject()["relativeL2"].toDouble();
    assertTest(calRel < 1e-4 && calCos > 0.9999,
               QString("Calibrated SwiGLU recovery failed: relL2=%1 cos=%2").arg(calRel).arg(calCos));
    assertTest(calRel < evenRel * 0.01 && calRel < oddRel * 0.01,
               QString("Calibrated error (%1) should beat unaligned even (%2) and odd (%3)").arg(calRel).arg(evenRel).arg(oddRel));

    // Verify native SafeTensors export loads cleanly via loadModel() with exact target shapes and zero wrappers.
    assertTest(res["nativeExport"].isObject(), "Native export receipt present");
    assertTest(res["nativeExport"].toObject()["customInferenceWrapper"] == false, "Zero custom inference wrappers");
    auto exportedModel = loadModel(nativeExportPath);
    assertTest(exportedModel.format == "SafeTensors" && exportedModel.tensors.size() == 3 && !exportedModel.expertInterchange,
               "Native SafeTensors export readable as standard checkpoint");

    // 3. Verify native BF16 Kimi-to-Qwen3.6 target shape export ([512, 2048] gate/up, [2048, 512] down).
    QString qwenExportPath = QDir(tmp).filePath("kimi-to-qwen36-native.safetensors");
    std::vector<double> qGate(512 * 2048, 0.01), qUp(512 * 2048, -0.02), qDown(2048 * 512, 0.03);
    auto qExp = calibrated::exportNativeExpertSafeTensors(qwenExportPath, qGate, qUp, qDown, 512, 2048, "BF16");
    assertTest(qExp.dtype == "BF16" && qExp.hidden == 2048 && qExp.intermediate == 512, "Qwen3.6 native export metadata");
    auto qModel = loadModel(qwenExportPath);
    assertTest(qModel.format == "SafeTensors" && qModel.tensors.size() == 3, "Qwen3.6 native SafeTensors loadable");
    for (const auto& t : qModel.tensors) {
        assertTest(t.dtype == "BF16", "Qwen3.6 native tensor BF16 dtype");
        if (t.name == "down_proj.weight") assertTest((t.shape == QVector<U64>{2048, 512}), "Qwen3.6 down_proj shape [2048, 512]");
        else assertTest((t.shape == QVector<U64>{512, 2048}), "Qwen3.6 gate/up shape [512, 2048]");
    }

    // 4. Fail-closed checks: missing calibration, dimension mismatch, non-numeric entry, export without calibration.
    int failClosed = 0;
    try { compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, QDir(tmp).filePath("does-not-exist.json")); } catch (...) { ++failClosed; }
    QString badDimPath = QDir(tmp).filePath("bad-dim-cal.json");
    putNew(badDimPath, R"({"sourceSamples":[[1,2,3]],"targetSamples":[[1,2]]})");
    try { compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, badDimPath); } catch (...) { ++failClosed; }
    QString badValPath = QDir(tmp).filePath("bad-val-cal.json");
    putNew(badValPath, R"({"sourceSamples":[["NaN",0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]],"targetSamples":[[0,0,0,0,0,0,0,0]]})");
    try { compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, badValPath); } catch (...) { ++failClosed; }
    try { compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, {}, QDir(tmp).filePath("should-not-exist.safetensors")); } catch (...) { ++failClosed; }
    assertTest(failClosed == 4, "Calibrated alignment fail-closed rejections");

    // 5. Degenerate all-zero paired sample in whitened mode must return rankUsed == 0 and refuse calibrated/verified status.
    QJsonArray zeroSrcRow, zeroTgtRow;
    for (int i = 0; i < dSrc; ++i) zeroSrcRow << 0.0;
    for (int j = 0; j < dTgt; ++j) zeroTgtRow << 0.0;
    QJsonObject zeroCalJson{
        {"sourceSamples", QJsonArray{zeroSrcRow}},
        {"targetSamples", QJsonArray{zeroTgtRow}},
        {"calibrationDataset", "all-zero-degenerate"},
    };
    QString zeroCalPath = QDir(tmp).filePath("all-zero-calibration.json");
    putNew(zeroCalPath, QJsonDocument(zeroCalJson).toJson(QJsonDocument::Compact));
    auto zeroRes = compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, zeroCalPath);
    assertTest(zeroRes["basisCorrespondence"].isObject(), "Degenerate calibration emits basisCorrespondence object");
    auto zeroBc = zeroRes["basisCorrespondence"].toObject();
    assertTest(zeroBc["rankUsed"].toInt() == 0, "All-zero calibration must report rankUsed == 0");
    assertTest(zeroBc["verified"] == false, "All-zero calibration must report verified == false");
    assertTest(zeroBc["status"] == "unverified_degenerate_calibration",
               "All-zero calibration must refuse calibrated/verified status");

    // 6. Native --export-target must fail closed and write zero files when calVerified == false.
    QString refusedUnverifiedExport = QDir(tmp).filePath("refused-unverified-export.safetensors");
    bool threwOnUnverifiedExport = false;
    try {
        compareCoordinateProjection(srcMoex, tgtMoex, {}, {}, {}, zeroCalPath, refusedUnverifiedExport);
    } catch (...) {
        threwOnUnverifiedExport = true;
    }
    assertTest(threwOnUnverifiedExport, "compareCoordinateProjection --export-target must throw when calVerified == false");
    assertTest(!QFileInfo::exists(refusedUnverifiedExport),
               "compareCoordinateProjection --export-target must write zero output files when calVerified == false");

    // 7. C++/TS parity: explicit rejection of 'cca' mode and negative ridge (< 0).
    std::vector<double> smallSrc{1.0, 0.0, 0.0, 1.0};
    std::vector<double> smallTgt{1.0, 0.0, 0.0, 1.0};
    bool rejectedCca = false;
    try {
        calibrated::solveRectangularProcrustes(smallSrc, smallTgt, 2, 2, 2, "cca");
    } catch (...) {
        rejectedCca = true;
    }
    assertTest(rejectedCca, "solveRectangularProcrustes must explicitly reject 'cca' mode");

    bool rejectedNegRidge = false;
    try {
        calibrated::solveRectangularProcrustes(smallSrc, smallTgt, 2, 2, 2, "whitened", -1e-4);
    } catch (...) {
        rejectedNegRidge = true;
    }
    assertTest(rejectedNegRidge, "solveRectangularProcrustes must reject negative ridge (< 0)");

    // 8. C++/TS parity: srcFfn < tgtFfn preserves existing target weights on unmatched slots (zero delta).
    const int pH = 4, pSrcFfn = 2, pTgtFfn = 4;
    std::vector<double> pSrcGate{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
    };
    std::vector<double> pSrcUp{
        0.5, 0.0, 0.0, 0.0,
        0.0, 0.5, 0.0, 0.0,
    };
    std::vector<double> pSrcDown(pH * pSrcFfn, 0.0);
    pSrcDown[0 * pSrcFfn + 0] = 0.25;
    pSrcDown[1 * pSrcFfn + 1] = 0.25;

    std::vector<double> pTgtGate{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 3.5, 0.0,
        0.0, 0.0, 0.0, -2.5,
    };
    std::vector<double> pTgtUp{
        0.5, 0.0, 0.0, 0.0,
        0.0, 0.5, 0.0, 0.0,
        0.0, 0.0, 1.25, 0.0,
        0.0, 0.0, 0.0, -1.75,
    };
    std::vector<double> pTgtDown(pH * pTgtFfn, 0.0);
    pTgtDown[0 * pTgtFfn + 0] = 0.25;
    pTgtDown[1 * pTgtFfn + 1] = 0.25;
    pTgtDown[2 * pTgtFfn + 2] = 4.25;
    pTgtDown[3 * pTgtFfn + 3] = -3.75;

    auto narrowAligned = calibrated::alignCoupledSwiGLUNeurons(
        pSrcGate, pSrcUp, pSrcDown, pSrcFfn, pTgtGate, pTgtUp, pTgtDown, pTgtFfn, pH);
    assertTest(narrowAligned.matchedNeurons == pSrcFfn, "srcFfn < tgtFfn should match all srcFfn neurons");
    // Unmatched target slots 2 and 3 must preserve existing target weights exactly.
    assertTest(std::abs(narrowAligned.gate[2 * pH + 2] - 3.5) < 1e-12 &&
                   std::abs(narrowAligned.gate[3 * pH + 3] - (-2.5)) < 1e-12,
               "srcFfn < tgtFfn must preserve unmatched target gate weights");
    assertTest(std::abs(narrowAligned.up[2 * pH + 2] - 1.25) < 1e-12 &&
                   std::abs(narrowAligned.up[3 * pH + 3] - (-1.75)) < 1e-12,
               "srcFfn < tgtFfn must preserve unmatched target up weights");
    assertTest(std::abs(narrowAligned.down[2 * pTgtFfn + 2] - 4.25) < 1e-12 &&
                   std::abs(narrowAligned.down[3 * pTgtFfn + 3] - (-3.75)) < 1e-12,
               "srcFfn < tgtFfn must preserve unmatched target down weights");
}

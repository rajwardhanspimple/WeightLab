void verifyBasisAlignment(const QString& tmpDir) {
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    // 1. Hungarian assignment exactness & parity with src/core/expertMatching.ts
    {
        // Rectangular 3x5 with negative and positive costs
        const QVector<double> cost35{
            -2.0, 4.0, 1.0, 0.5, 3.0,
             3.0,-1.0, 2.0, 1.5, 0.0,
             1.0, 2.0,-3.0, 4.0, 2.0
        };
        const auto res = hungarianAssignment(cost35, 3, 5);
        assertTest(res.rowToCol == QVector<int>({0, 1, 2}), "Hungarian 3x5 optimal row assignment");
        assertTest(res.colToRow == QVector<int>({0, 1, 2, -1, -1}), "Hungarian 3x5 col inverse");
        assertTest(std::abs(res.totalCost - (-6.0)) < 1e-12, "Hungarian 3x5 exact totalCost");

        // Transposed rectangular 5x3 (rows > cols)
        const QVector<double> cost53{
            5.0, 9.0, 8.0,
            7.0, 5.1, 6.0,
            6.0, 8.0, 5.2,
            9.0, 9.0, 9.0,
            8.0, 7.0, 9.0
        };
        const auto res53 = hungarianAssignment(cost53, 5, 3);
        assertTest(res53.rowToCol == QVector<int>({0, 1, 2, -1, -1}), "Hungarian 5x3 shifted positive cost");
        assertTest(std::abs(res53.totalCost - 15.3) < 1e-12, "Hungarian 5x3 totalCost");

        // Tie-breaking determinism (all equal costs -> identity smallest-index assignment)
        const QVector<double> ties(16, 1.0);
        const auto resTie = hungarianAssignment(ties, 4, 4);
        assertTest(resTie.rowToCol == QVector<int>({0, 1, 2, 3}), "Hungarian smallest-index tie-break");

        // Coupled SwiGLU neuron permutation invariance:
        // Permuting gate rows, up rows, and down columns by the same permutation
        // preserves SwiGLU(x) to machine precision.
        SwiGLUWeights w;
        w.hidden = 6;
        w.intermediate = 4;
        w.gate.resize(4, 6);
        w.up.resize(4, 6);
        w.down.resize(6, 4);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 6; ++j) {
                w.gate(i, j) = std::sin(double((i + 1) * (j + 2)) * 0.31);
                w.up(i, j) = std::cos(double((i + 2) * (j + 1)) * 0.27);
                w.down(j, i) = std::sin(double((i + 3) * (j + 3)) * 0.19);
            }
        }
        QVector<double> gVec(w.gate.data(), w.gate.data() + w.gate.size());
        QVector<double> uVec(w.up.data(), w.up.data() + w.up.size());
        QVector<double> dVec(w.down.data(), w.down.data() + w.down.size());
        QVector<double> pg, pu, pd;
        applyCoupledSwiGLUNeuronMap(gVec, uVec, dVec, 4, 6, QVector<int>({2, 0, 3, 1}), pg, pu, pd);
        SwiGLUWeights wp;
        wp.hidden = 6;
        wp.intermediate = 4;
        wp.gate = Eigen::Map<const RowMat>(pg.constData(), 4, 6);
        wp.up = Eigen::Map<const RowMat>(pu.constData(), 4, 6);
        wp.down = Eigen::Map<const RowMat>(pd.constData(), 6, 4);
        Eigen::VectorXd x(6);
        x << 0.4, -0.7, 1.1, -0.2, 0.9, -0.5;
        const double diff = (swiGLUForward(w, x) - swiGLUForward(wp, x)).norm();
        assertTest(diff < 1e-13, "Coupled SwiGLU permutation preserves exact forward output");
    }

    // 2. Fail-closed Ridge validation (invalid lambda, non-finite inputs, ill-conditioned system)
    {
        RowMat H(4, 4);
        H.setIdentity();
        AlignmentOptions badLambda;
        badLambda.lambda = 0.0;
        bool threw = false;
        try { fitWhitenedRidgeAlignment(H, H, badLambda); } catch (...) { threw = true; }
        assertTest(threw, "Ridge rejects lambda == 0");

        badLambda.lambda = -1.0;
        threw = false;
        try { fitWhitenedRidgeAlignment(H, H, badLambda); } catch (...) { threw = true; }
        assertTest(threw, "Ridge rejects negative lambda");

        RowMat Hnan = H;
        Hnan(1, 2) = std::numeric_limits<double>::quiet_NaN();
        AlignmentOptions okOpts;
        okOpts.lambda = 1e-2;
        threw = false;
        try { fitWhitenedRidgeAlignment(Hnan, H, okOpts); } catch (...) { threw = true; }
        assertTest(threw, "Ridge rejects NaN activations");

        RowMat Hill(4, 6);
        Hill.setZero();
        Hill(0, 0) = 1e8;
        AlignmentOptions strictCondUnwhitened;
        strictCondUnwhitened.lambda = 1e-4;
        strictCondUnwhitened.maxConditionNumber = 1e10;
        strictCondUnwhitened.whiten = false;
        threw = false;
        try { fitWhitenedRidgeAlignment(Hill, Hill.leftCols(4), strictCondUnwhitened); } catch (...) { threw = true; }
        assertTest(threw, "Unwhitened Ridge rejects ill-conditioned system exceeding maxConditionNumber");

        AlignmentOptions strictCondWhitened;
        strictCondWhitened.lambda = 1e-12;
        strictCondWhitened.maxConditionNumber = 1e10;
        strictCondWhitened.whiten = true;
        threw = false;
        try { fitWhitenedRidgeAlignment(Hill, Hill.leftCols(4), strictCondWhitened); } catch (...) { threw = true; }
        assertTest(threw, "Whitened Ridge rejects ill-conditioned system exceeding maxConditionNumber");

        // Regression: single all-zero paired row (dual path N=1 < d) must fail closed
        // for both whitened and unwhitened Ridge (never emit a verified operator).
        RowMat Zsrc1 = RowMat::Zero(1, 8);
        RowMat Ztgt1 = RowMat::Zero(1, 4);
        for (bool wh : {true, false}) {
            AlignmentOptions zOpts;
            zOpts.lambda = 1e-2;
            zOpts.whiten = wh;
            threw = false;
            try { fitWhitenedRidgeAlignment(Zsrc1, Ztgt1, zOpts); } catch (...) { threw = true; }
            assertTest(threw, wh
                ? "Whitened Ridge fails closed on single all-zero paired row"
                : "Tikhonov Ridge fails closed on single all-zero paired row");
        }

        // Regression: multi-row all-zero (primal path N >= d) and one-sided zero inputs fail closed
        RowMat Zprimal = RowMat::Zero(6, 4);
        RowMat NZprimal = RowMat::Identity(6, 4);
        threw = false;
        try { fitWhitenedRidgeAlignment(Zprimal, Zprimal, okOpts); } catch (...) { threw = true; }
        assertTest(threw, "Ridge fails closed on primal all-zero calibration inputs");

        threw = false;
        try { fitWhitenedRidgeAlignment(NZprimal, Zprimal, okOpts); } catch (...) { threw = true; }
        assertTest(threw, "Ridge fails closed when target calibration activations are all-zero");

        threw = false;
        try { fitWhitenedRidgeAlignment(Zprimal, NZprimal, okOpts); } catch (...) { threw = true; }
        assertTest(threw, "Ridge fails closed when source calibration activations are all-zero");

        // Regression: non-zero src and non-zero tgt with zero cross-covariance (H_src^T H_tgt == 0)
        // must fail closed in both dual (N < d) and primal (N >= d) paths and with maxRank truncation.
        RowMat OrthSrcDual = RowMat::Zero(2, 6);
        RowMat OrthTgtDual = RowMat::Zero(2, 4);
        OrthSrcDual(0, 0) = 1.0;
        OrthTgtDual(1, 0) = 1.0;
        threw = false;
        try { fitWhitenedRidgeAlignment(OrthSrcDual, OrthTgtDual, okOpts); } catch (...) { threw = true; }
        assertTest(threw, "Dual Ridge fails closed on zero cross-covariance calibration inputs");

        AlignmentOptions truncOpts = okOpts;
        truncOpts.maxRank = 2;
        threw = false;
        try { fitWhitenedRidgeAlignment(OrthSrcDual, OrthTgtDual, truncOpts); } catch (...) { threw = true; }
        assertTest(threw, "Truncated dual Ridge fails closed on zero cross-covariance calibration inputs");

        RowMat OrthSrcPrimal = RowMat::Zero(6, 4);
        RowMat OrthTgtPrimal = RowMat::Zero(6, 4);
        OrthSrcPrimal(0, 0) = 1.0;
        OrthSrcPrimal(1, 1) = 1.0;
        OrthTgtPrimal(2, 0) = 1.0;
        OrthTgtPrimal(3, 1) = 1.0;
        threw = false;
        try { fitWhitenedRidgeAlignment(OrthSrcPrimal, OrthTgtPrimal, okOpts); } catch (...) { threw = true; }
        assertTest(threw, "Primal Ridge fails closed on zero cross-covariance calibration inputs");
    }

    // 2b. Explicit diagonal RMS whitening behavior and accurate whitening labels
    {
        const int N = 16;
        const int d = 4;
        RowMat Hsrc(N, d);
        RowMat Htgt(N, d);
        // Heterogeneous channel scales spanning 4 orders of magnitude (100x vs 0.01x)
        const double scales[d]{100.0, 1.0, 0.01, 0.01};
        Eigen::MatrixXd trueT(d, d);
        trueT << 0.5, -0.2, 0.1, 0.0,
                 0.0,  0.8, 0.3,-0.1,
                 0.2,  0.0, 0.9, 0.4,
                -0.1,  0.3,-0.2, 0.7;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < d; ++j) {
                const double base = std::sin(double((i + 1) * (j + 2) * 7 + i * 5) * 0.37) +
                                    0.4 * std::cos(double((i + 3) * (j + 1) * 11) * 0.29);
                Hsrc(i, j) = base * scales[j];
            }
        }
        Htgt = Hsrc * trueT;

        AlignmentOptions whitenedOpts;
        whitenedOpts.mode = AlignmentMode::WhitenedRidge;
        whitenedOpts.lambda = 1e-3;
        whitenedOpts.whiten = true;
        const BasisAlignmentOperator opW = fitWhitenedRidgeAlignment(Hsrc, Htgt, whitenedOpts);
        assertTest(opW.ridge.whitened && opW.ridge.whiteningMethod == "diagonal_rms",
                   "Whitened Ridge records explicit diagonal_rms whitening");
        assertTest(opW.basisCorrespondence == "verified-whitened-ridge",
                   "Whitened Ridge sets verified-whitened-ridge correspondence");

        AlignmentOptions unwhitenedOpts;
        unwhitenedOpts.mode = AlignmentMode::WhitenedRidge;
        unwhitenedOpts.lambda = 1e-3;
        unwhitenedOpts.whiten = false;
        const BasisAlignmentOperator opU = fitWhitenedRidgeAlignment(Hsrc, Htgt, unwhitenedOpts);
        assertTest(!opU.ridge.whitened && opU.ridge.whiteningMethod == "none",
                   "Unwhitened Ridge records whitened=false and whiteningMethod=none");
        assertTest(opU.basisCorrespondence == "verified-tikhonov-ridge" &&
                   !opU.basisCorrespondence.contains("whitened"),
                   "Unwhitened Ridge does not label result as whitened");

        // On small-scale channels (rows 2..3 of T_out), diagonal RMS whitening avoids
        // catastrophic shrinkage and achieves much lower operator error than unwhitened Ridge.
        const double errW = (opW.outputMap.bottomRows(2) - trueT.bottomRows(2)).norm();
        const double errU = (opU.outputMap.bottomRows(2) - trueT.bottomRows(2)).norm();
        assertTest((opW.outputMap - opU.outputMap).norm() > 0.1,
                   "Whitened and unwhitened Ridge produce distinct operators on heterogeneously scaled features");
        assertTest(errW < 0.1 && errW < errU * 0.2,
                   QString("Whitened Ridge should recover small-scale channels far more accurately than unwhitened (errW=%1, errU=%2)")
                       .arg(errW).arg(errU));
    }

    // 3. High-dimensional 7168 -> 2048 and 3584 -> 2048 whitened Ridge + low-rank SVD solves
    {
        QElapsedTimer timer;
        timer.start();
        const int N = 48;
        const int dSrc = 7168;
        const int dTgt = 2048;

        // Deterministic low-rank paired basis transform test at full Kimi -> Qwen3.6 width (7168 -> 2048)
        RowMat hSrc(N, dSrc);
        RowMat hTgt(N, dTgt);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < dSrc; ++j) {
                hSrc(i, j) = std::sin(double((i + 1) * (j + 1) * 13 + j * 7) * 0.0017) * 0.05;
            }
        }
        // Known linear map between source and target subspaces: hTgt(:, c) = hSrc(:, 3*c + 5) - 0.5 * hSrc(:, 3*c + 1)
        for (int i = 0; i < N; ++i) {
            for (int c = 0; c < dTgt; ++c) {
                hTgt(i, c) = hSrc(i, 3 * c + 5) - 0.5 * hSrc(i, 3 * c + 1);
            }
        }

        AlignmentOptions opts;
        opts.mode = AlignmentMode::WhitenedRidge;
        opts.lambda = 1e-4;
        opts.maxRank = 48;
        const BasisAlignmentOperator op = fitWhitenedRidgeAlignment(hSrc, hTgt, opts);
        assertTest(op.srcHidden == 7168 && op.tgtHidden == 2048, "7168x2048 Ridge dimensions");
        assertTest(op.calibrated && op.basisCorrespondence == "verified-whitened-ridge", "7168x2048 verified basisCorrespondence");
        assertTest(op.ridge.usedDualSolver && op.lowRankStored && op.rank <= 48, "7168x2048 dual Woodbury + low-rank SVD");

        const RowMat pred = (hSrc * op.outputLeft) * op.outputRight.transpose();
        const double relErr = (pred - hTgt).norm() / hTgt.norm();
        assertTest(relErr < 1e-2, QString("7168x2048 Ridge reconstruction error too high: %1").arg(relErr));
        assertTest(timer.elapsed() < 15000, "7168x2048 Ridge + SVD solve completed within bounded time");

        // 3584 -> 2048 latent-width Ridge solve
        const RowMat hLat = hSrc.leftCols(3584);
        RowMat hTgtLat(N, 2048);
        for (int i = 0; i < N; ++i) {
            for (int c = 0; c < 2048; ++c) {
                hTgtLat(i, c) = 0.7 * hLat(i, c) + 0.3 * hLat(i, (c + 1500) % 3584);
            }
        }
        const BasisAlignmentOperator opLat = fitWhitenedRidgeAlignment(hLat, hTgtLat, opts);
        const double relErrLat = (((hLat * opLat.outputLeft) * opLat.outputRight.transpose()) - hTgtLat).norm() / hTgtLat.norm();
        assertTest(opLat.srcHidden == 3584 && opLat.tgtHidden == 2048 && relErrLat < 1e-2, "3584x2048 Ridge solve accuracy");
    }

    // 4. Weight-space SVD high-dimensional solve (3584 -> 2048) marks uncalibrated basis correspondence
    {
        SwiGLUWeights src, tgt;
        src.hidden = 3584; src.intermediate = 32;
        tgt.hidden = 2048; tgt.intermediate = 16;
        src.gate.resize(32, 3584); src.up.resize(32, 3584); src.down.resize(3584, 32);
        tgt.gate.resize(16, 2048); tgt.up.resize(16, 2048); tgt.down.resize(2048, 16);
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 3584; ++j) {
                const double v = std::sin(double((i + 1) * (j + 1) * 19 + j * 3) * 0.004) * 0.08;
                src.gate(i, j) = v;
                src.up(i, j) = std::cos(double((i + 2) * (j + 1) * 11 + j * 5) * 0.004) * 0.08;
                src.down(j, i) = v * 0.5;
            }
        }
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 2048; ++j) {
                const double v = std::sin(double((i + 1) * (j + 1) * 17 + j * 7) * 0.005) * 0.08;
                tgt.gate(i, j) = v;
                tgt.up(i, j) = std::cos(double((i + 3) * (j + 1) * 13 + j * 3) * 0.005) * 0.08;
                tgt.down(j, i) = v * 0.5;
            }
        }
        AlignmentOptions svdOpts;
        svdOpts.mode = AlignmentMode::WeightSpaceSvd;
        svdOpts.maxRank = 24;
        const BasisAlignmentOperator svdOp = fitWeightSpaceSvdAlignment(src, tgt, svdOpts);
        assertTest(!svdOp.calibrated && svdOp.basisCorrespondence.contains("weight-space-only"),
                   "Weight-space SVD explicitly marks uncalibrated basis correspondence");
        assertTest(svdOp.rank == 24 && svdOp.outputRank == 24 && svdOp.inputRank == 24 &&
                   svdOp.srcHidden == 3584 && svdOp.tgtHidden == 2048, "Weight-space SVD geometry");
    }

    // 5. End-to-end alignExpertOffline on rotated/permuted SwiGLU experts -> SafeTensors + artifact JSON
    {
        // Construct a target expert (H=8, F=4) and a source expert (H=16, F=6) whose first 8
        // coordinates are embedded via an orthogonal matrix Q (not identity) + neuron permutation.
        const int Hsrc = 16, Fsrc = 6, Htgt = 8, Ftgt = 4;
        // Orthonormal columns Q [16 x 8] (non-trivial rotation across all 16 source coordinates)
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(Hsrc, Htgt);
        for (int j = 0; j < Htgt; ++j) {
            const double ang = double(j + 1) * 0.43;
            Q(2 * j, j) = std::cos(ang);
            Q(2 * j + 1, j) = std::sin(ang);
        }
        // Target expert weights
        SwiGLUWeights tgt;
        tgt.hidden = Htgt; tgt.intermediate = Ftgt;
        tgt.gate.resize(Ftgt, Htgt); tgt.up.resize(Ftgt, Htgt); tgt.down.resize(Htgt, Ftgt);
        for (int i = 0; i < Ftgt; ++i) {
            for (int j = 0; j < Htgt; ++j) {
                tgt.gate(i, j) = std::sin(double((i + 1) * 5 + j * 3) * 0.37) * 0.6;
                tgt.up(i, j) = std::cos(double((i + 2) * 7 + j * 2) * 0.29) * 0.6;
                tgt.down(j, i) = std::sin(double((i + 3) * 4 + j * 5) * 0.31) * 0.5;
            }
        }
        // Source expert embeds target neurons into permuted slots {4, 1, 5, 2} in rotated basis Q
        SwiGLUWeights src;
        src.hidden = Hsrc; src.intermediate = Fsrc;
        src.gate = RowMat::Zero(Fsrc, Hsrc);
        src.up = RowMat::Zero(Fsrc, Hsrc);
        src.down = RowMat::Zero(Hsrc, Fsrc);
        const int perm[4]{4, 1, 5, 2};
        for (int k = 0; k < Ftgt; ++k) {
            src.gate.row(perm[k]) = tgt.gate.row(k) * Q.transpose();
            src.up.row(perm[k]) = tgt.up.row(k) * Q.transpose();
            src.down.col(perm[k]) = Q * tgt.down.col(k);
        }

        // Helper to write a clean F32 SafeTensors expert file
        auto writeExpertSafe = [](const QString& path, const SwiGLUWeights& w) {
            auto toF32 = [](const RowMat& m) {
                QByteArray b(int(m.size() * 4), Qt::Uninitialized);
                auto* dst = reinterpret_cast<uchar*>(b.data());
                for (Eigen::Index i = 0; i < m.size(); ++i) {
                    float f = float(m.data()[i]);
                    quint32 bits = 0; std::memcpy(&bits, &f, 4);
                    qToLittleEndian<quint32>(bits, dst + i * 4);
                }
                return b;
            };
            const QByteArray g = toF32(w.gate), u = toF32(w.up), d = toF32(w.down);
            const QJsonObject hdr{
                {"gate.weight", QJsonObject{{"dtype","F32"},{"shape",QJsonArray{w.intermediate,w.hidden}},{"data_offsets",QJsonArray{0,g.size()}}}},
                {"up.weight", QJsonObject{{"dtype","F32"},{"shape",QJsonArray{w.intermediate,w.hidden}},{"data_offsets",QJsonArray{g.size(),g.size()+u.size()}}}},
                {"down.weight", QJsonObject{{"dtype","F32"},{"shape",QJsonArray{w.hidden,w.intermediate}},{"data_offsets",QJsonArray{g.size()+u.size(),g.size()+u.size()+d.size()}}}}
            };
            QByteArray hb = QJsonDocument(hdr).toJson(QJsonDocument::Compact);
            QByteArray len(8, '\0');
            qToLittleEndian<quint64>(quint64(hb.size()), reinterpret_cast<uchar*>(len.data()));
            putNew(path, len + hb + g + u + d);
        };

        const QString srcPath = QDir(tmpDir).filePath("align-src.safetensors");
        const QString tgtPath = QDir(tmpDir).filePath("align-tgt.safetensors");
        writeExpertSafe(srcPath, src);
        writeExpertSafe(tgtPath, tgt);

        // Paired activations: hTgt [24 x 8], hSrc = hTgt * Q^T [24 x 16]
        QJsonArray srcActArr, tgtActArr, probeArr;
        for (int n = 0; n < 24; ++n) {
            Eigen::VectorXd xt(Htgt);
            for (int j = 0; j < Htgt; ++j) xt(j) = std::sin(double((n + 1) * (j + 1) * 7 + n * 3 + j * 13) * 0.23) + 0.3 * std::cos(double((n + 2) * (j + 3)) * 0.41);
            const Eigen::VectorXd xs = Q * xt;
            QJsonArray rT, rS;
            for (int j = 0; j < Htgt; ++j) rT.append(xt(j));
            for (int j = 0; j < Hsrc; ++j) rS.append(xs(j));
            tgtActArr.append(rT);
            srcActArr.append(rS);
            if (n < 6) probeArr.append(rT);
        }
        const QString actPath = QDir(tmpDir).filePath("align-activations.json");
        putNew(actPath, QJsonDocument(QJsonObject{{"src", srcActArr}, {"tgt", tgtActArr}, {"probes", probeArr}}).toJson(QJsonDocument::Compact));

        const QString outExpert = QDir(tmpDir).filePath("aligned-target.safetensors");
        const QString outArtifact = QDir(tmpDir).filePath("aligned-artifact.json");
        const QJsonObject receipt = alignExpertOffline(
            srcPath, tgtPath, outExpert, outArtifact, "whitened-ridge", actPath, 1e-6, 0, "F32", {});

        assertTest(receipt["schema"] == "weightlab.align-expert-receipt/1", "Alignment receipt schema");
        assertTest(receipt["calibrated"] == true && receipt["basisCorrespondence"] == "verified-whitened-ridge",
                   "Alignment receipt verified basisCorrespondence");
        assertTest(receipt["runtimeWrapperRequired"] == false, "Zero runtime wrapper required");

        const QJsonObject ver = receipt["verification"].toObject();
        assertTest(ver["alignedRelativeL2"].toDouble() < 1e-3,
                   QString("Aligned relative L2 should be near zero, got %1").arg(ver["alignedRelativeL2"].toDouble()));
        assertTest(ver["baselineRelativeL2"].toDouble() > 0.5, "Unaligned baseline error is large");
        assertTest(ver["alignedCosine"].toDouble() > 0.9999, "Aligned cosine similarity near 1.0");

        // Verify exported SafeTensors readback matches target shapes & dtype
        const Model exportedModel = loadModel(outExpert);
        assertTest(exportedModel.format == "SafeTensors" && exportedModel.tensors.size() == 3, "Exported SafeTensors readback");
        assertTest(hashFile(outExpert) == receipt["exportedTarget"].toObject()["fileSHA256"].toString(),
                   "Exported SafeTensors SHA-256 matches receipt");

        // Verify native MOEX v7 export passes full round-trip readback, sampling, scope, and tamper rejection
        const QString outMoex = QDir(tmpDir).filePath("aligned-target.moex");
        const QString outMoexArtifact = QDir(tmpDir).filePath("aligned-moex-artifact.json");
        const QJsonObject moexReceipt = alignExpertOffline(
            srcPath, tgtPath, outMoex, outMoexArtifact, "whitened-ridge", actPath, 1e-6, 0, "F32", {});
        assertTest(moexReceipt["exportedTarget"].toObject()["format"] == "MOEX v7",
                   "MOEX export receipt reports MOEX v7 format");
        const Model moexModel = loadModel(outMoex);
        assertTest(moexModel.format == "MOEX v7" && moexModel.alignedExpert && !moexModel.derivedOperator &&
                   !moexModel.verifiedArchive && !moexModel.editableCheckpoint() && moexModel.tensors.size() == 3,
                   "Exported MOEX v7 round-trip readback contract");
        assertTest(moexModel.tensors[0].name == "gate.weight" && moexModel.tensors[0].dtype == "F32" &&
                   moexModel.tensors[0].shape == QVector<U64>({U64(Ftgt), U64(Htgt)}) &&
                   moexModel.tensors[2].name == "down.weight" &&
                   moexModel.tensors[2].shape == QVector<U64>({U64(Htgt), U64(Ftgt)}),
                   "Exported MOEX v7 tensor names, dtype, and shapes");
        assertTest(hashFile(outMoex) == moexReceipt["exportedTarget"].toObject()["fileSHA256"].toString(),
                   "Exported MOEX v7 SHA-256 matches receipt");
        const Sample moexSample = sample(moexModel, 0, 16);
        assertTest(moexSample.values.size() == 16 && moexSample.nonFinite == 0,
                   "Exported MOEX v7 chunk-verified sample readback");
        const WorkspaceScope moexScope = workspaceScope(&moexModel, nullptr);
        assertTest(moexScope.type == "aligned-v7", "MOEX v7 workspace scope is aligned-v7");
        for (const auto& t : moexScope.tasks) {
            assertTest(t.key != "transfer" && t.key != "binding" && t.key != "export" && t.key != "derivedReplay",
                       "MOEX v7 scope never promises staging, binding, export, or v3 replay");
        }
        // Tamper a payload byte -> must fail closed on readback
        QByteArray badMoex = readBytes(outMoex);
        badMoex[badMoex.size() - 1] = char(badMoex.back() ^ 0x01);
        const QString tamperedMoexPath = QDir(tmpDir).filePath("aligned-target-tampered.moex");
        putNew(tamperedMoexPath, badMoex);
        bool moexTamperRejected = false;
        try { loadModel(tamperedMoexPath); } catch (...) { moexTamperRejected = true; }
        assertTest(moexTamperRejected, "Tampered MOEX v7 payload fails closed");

        // Regression: single all-zero paired row JSON fails closed end-to-end in alignExpertOffline
        {
            QJsonArray zSrcRow, zTgtRow;
            for (int j = 0; j < Hsrc; ++j) zSrcRow.append(0.0);
            for (int j = 0; j < Htgt; ++j) zTgtRow.append(0.0);
            const QString zeroActPath = QDir(tmpDir).filePath("align-zero-activations.json");
            putNew(zeroActPath, QJsonDocument(QJsonObject{
                {"src", QJsonArray{zSrcRow}},
                {"tgt", QJsonArray{zTgtRow}}
            }).toJson(QJsonDocument::Compact));
            bool zeroOfflineRejected = false;
            try {
                alignExpertOffline(
                    srcPath, tgtPath,
                    QDir(tmpDir).filePath("aligned-zero-fail.safetensors"),
                    QDir(tmpDir).filePath("aligned-zero-fail.json"),
                    "whitened-ridge", zeroActPath, 1e-2, 0, "F32", {});
            } catch (...) {
                zeroOfflineRejected = true;
            }
            assertTest(zeroOfflineRejected, "alignExpertOffline fails closed on single all-zero paired activation row");
        }

        // Regression: mismatched alignmentMode + basisCorrespondence pairs in MOEX v7
        // (with otherwise valid manifest SHA-256 and valid chunk SHA-256s) must be rejected by readAlignedMoexModel.
        {
            const QByteArray goodMoex = readBytes(outMoex);
            const quint32 origManifestLen = qFromLittleEndian<quint32>(
                reinterpret_cast<const uchar*>(goodMoex.constData() + 8));
            const QByteArray payload = goodMoex.mid(64 + int(origManifestLen));
            const QJsonObject baseManifest = QJsonDocument::fromJson(goodMoex.mid(64, int(origManifestLen))).object();

            auto writeMutatedMoex = [&](const QString& fname, const QString& modeVal, const QString& basisVal) {
                QJsonObject m = baseManifest;
                m["alignmentMode"] = modeVal;
                m["basisCorrespondence"] = basisVal;
                const QByteArray json = QJsonDocument(m).toJson(QJsonDocument::Compact);
                const QByteArray manifestSha = QCryptographicHash::hash(json, QCryptographicHash::Sha256);
                QByteArray prefix(64, '\0');
                std::memcpy(prefix.data(), "MOEX\x07", 5);
                qToLittleEndian<quint32>(quint32(json.size()), reinterpret_cast<uchar*>(prefix.data() + 8));
                std::memcpy(prefix.data() + 12, manifestSha.constData(), 32);
                const QString path = QDir(tmpDir).filePath(fname);
                putNew(path, prefix + json + payload);
                return path;
            };

            const QString badPair1 = writeMutatedMoex(
                "moex-bad-pair-svd-whitened.moex", "weight_space_svd", "verified-whitened-ridge");
            bool rej1 = false;
            try { loadModel(badPair1); } catch (...) { rej1 = true; }
            assertTest(rej1, "MOEX v7 rejects weight_space_svd paired with verified-whitened-ridge");

            const QString badPair2 = writeMutatedMoex(
                "moex-bad-pair-svd-tikhonov.moex", "weight_space_svd", "verified-tikhonov-ridge");
            bool rej2 = false;
            try { loadModel(badPair2); } catch (...) { rej2 = true; }
            assertTest(rej2, "MOEX v7 rejects weight_space_svd paired with verified-tikhonov-ridge");

            const QString badPair3 = writeMutatedMoex(
                "moex-bad-pair-ridge-uncal.moex", "whitened_ridge", "weight-space-only (uncalibrated basis rotation ambiguity)");
            bool rej3 = false;
            try { loadModel(badPair3); } catch (...) { rej3 = true; }
            assertTest(rej3, "MOEX v7 rejects whitened_ridge paired with weight-space-only label");

            const QString goodSvdPair = writeMutatedMoex(
                "moex-good-pair-svd.moex", "weight_space_svd", "weight-space-only (uncalibrated basis rotation ambiguity)");
            const Model goodSvdModel = loadModel(goodSvdPair);
            assertTest(goodSvdModel.alignedExpert && goodSvdModel.format == "MOEX v7",
                       "MOEX v7 accepts valid weight_space_svd + weight-space-only pair");
        }

        // Reload MOEX v7 as an input to alignExpertOffline (full input->output MOEX round-trip)
        const QString outMoexRoundTrip = QDir(tmpDir).filePath("aligned-roundtrip.safetensors");
        const QString outMoexRoundTripArtifact = QDir(tmpDir).filePath("aligned-roundtrip.json");
        const QJsonObject rtReceipt = alignExpertOffline(
            outMoex, tgtPath, outMoexRoundTrip, outMoexRoundTripArtifact, "weight-svd", {}, 1e-2, 8, "F32", {});
        assertTest(rtReceipt["schema"] == "weightlab.align-expert-receipt/1" &&
                   rtReceipt["srcHidden"] == Htgt && rtReceipt["srcIntermediate"] == Ftgt,
                   "MOEX v7 reloads cleanly as alignment input");

        // Verify weight-svd mode runs without activations and marks uncalibrated
        const QString outSvdExpert = QDir(tmpDir).filePath("aligned-svd.safetensors");
        const QString outSvdArtifact = QDir(tmpDir).filePath("aligned-svd.json");
        const QJsonObject svdReceipt = alignExpertOffline(
            srcPath, tgtPath, outSvdExpert, outSvdArtifact, "weight-svd", {}, 1e-2, 8, "BF16", {});
        assertTest(svdReceipt["calibrated"] == false &&
                   svdReceipt["basisCorrespondence"].toString().contains("weight-space-only"),
                   "Weight-SVD receipt marks uncalibrated");
        const Model svdModel = loadModel(outSvdExpert);
        assertTest(svdModel.format == "SafeTensors" && svdModel.tensors[0].dtype == "BF16",
                   "Weight-SVD BF16 SafeTensors export verified");
    }

    // 6. Regression: asymmetric Whitened/Tikhonov Ridge low-rank factorization (r_out = 6, r_in = 4)
    //    preserves separate outputRank/inputRank without truncating the higher-rank direction.
    {
        const int N = 16;
        const int d = 8;
        RowMat Hsrc = RowMat::Zero(N, d);
        RowMat Htgt = RowMat::Zero(N, d);
        for (int i = 0; i < 4; ++i) {
            Hsrc(i, i) = 1.0;
            Htgt(i, i) = 1.0;
        }
        for (int i = 4; i < 6; ++i) {
            Hsrc(i, i) = 1e-4;
            Htgt(i, i) = 3e4;
        }
        AlignmentOptions asymOpts;
        asymOpts.mode = AlignmentMode::WhitenedRidge;
        asymOpts.lambda = 1e-1;
        asymOpts.maxConditionNumber = 1e12;
        asymOpts.maxRank = 7; // < min(8, 8) -> lowRankStored = true
        asymOpts.whiten = false;

        const BasisAlignmentOperator asymOp = fitWhitenedRidgeAlignment(Hsrc, Htgt, asymOpts);
        assertTest(asymOp.lowRankStored, "Asymmetric Ridge uses low_rank storage");
        assertTest(asymOp.outputRank == 6 && asymOp.inputRank == 4 && asymOp.rank == 4,
                   QString("Expected asymmetric ranks outputRank=6, inputRank=4, rank=4; got out=%1 in=%2 rank=%3")
                       .arg(asymOp.outputRank).arg(asymOp.inputRank).arg(asymOp.rank));
        assertTest(asymOp.outputLeft.cols() == 6 && asymOp.outputRight.cols() == 6 &&
                   asymOp.inputLeft.cols() == 4 && asymOp.inputRight.cols() == 4,
                   "Asymmetric low-rank factor matrices preserve full directional columns without truncation");

        SwiGLUWeights dummy;
        dummy.hidden = d;
        dummy.intermediate = 4;
        dummy.gate = RowMat::Identity(4, d);
        dummy.up = RowMat::Identity(4, d);
        dummy.down = RowMat::Identity(d, 4);
        const AlignedExpertResult asymAligned = applyAlignmentAndMatchNeurons(dummy, dummy, asymOp, 64);
        const QJsonObject asymArtifact = buildBasisAlignmentArtifact(asymOp, asymAligned, asymOpts);
        assertTest(asymArtifact["representation"] == "low_rank" &&
                   asymArtifact["outputRank"].toInt() == 6 &&
                   asymArtifact["inputRank"].toInt() == 4 &&
                   asymArtifact["rank"].toInt() == 4,
                   "Serialized asymmetric artifact emits outputRank=6, inputRank=4, rank=4");
        const QJsonObject asymOps = asymArtifact["operators"].toObject();
        const int outBytes = QByteArray::fromBase64(asymOps["outputLeftB64"].toString().toLatin1()).size();
        const int inBytes = QByteArray::fromBase64(asymOps["inputLeftB64"].toString().toLatin1()).size();
        assertTest(outBytes == d * 6 * 4 && inBytes == d * 4 * 4,
                   "Serialized asymmetric factor payloads match outputRank=6 and inputRank=4 byte lengths");
    }

    // 7. Regression: fitWeightSpaceSvdAlignment rejects all-zero / sub-threshold weight matrices
    //    and caps rank-deficient matrices to their true numerical rank.
    {
        auto makeExpert = [](int h, int f, bool zero) {
            SwiGLUWeights w;
            w.hidden = h;
            w.intermediate = f;
            w.gate = RowMat::Zero(f, h);
            w.up = RowMat::Zero(f, h);
            w.down = RowMat::Zero(h, f);
            if (!zero) {
                for (int i = 0; i < std::min(f, h); ++i) {
                    w.gate(i, i) = 0.5 + 0.1 * double(i);
                    w.up(i, i) = -0.3 - 0.05 * double(i);
                    w.down(i, i) = 0.4;
                }
            }
            return w;
        };

        AlignmentOptions svdOpts;
        svdOpts.mode = AlignmentMode::WeightSpaceSvd;
        svdOpts.maxRank = 4;

        // Small (<= 384 exact BDCSVD path)
        const SwiGLUWeights nzSmall = makeExpert(8, 4, false);
        const SwiGLUWeights zSmall = makeExpert(8, 4, true);
        bool rejZeroSrc = false;
        try { fitWeightSpaceSvdAlignment(zSmall, nzSmall, svdOpts); } catch (...) { rejZeroSrc = true; }
        assertTest(rejZeroSrc, "Weight-space SVD rejects all-zero source weight matrix");

        bool rejZeroTgt = false;
        try { fitWeightSpaceSvdAlignment(nzSmall, zSmall, svdOpts); } catch (...) { rejZeroTgt = true; }
        assertTest(rejZeroTgt, "Weight-space SVD rejects all-zero target weight matrix");

        // Sub-threshold noise (squaredNorm <= 1e-24) also fails closed
        SwiGLUWeights tiny = zSmall;
        tiny.gate(0, 0) = 1e-14;
        bool tinyRejected = false;
        try { fitWeightSpaceSvdAlignment(tiny, nzSmall, svdOpts); } catch (...) { tinyRejected = true; }
        assertTest(tinyRejected, "Weight-space SVD fails closed on sub-threshold zero-energy expert");

        // Rank-2 expert caps returned SVD columns to effectiveRank == 2 even when maxRank == 6
        SwiGLUWeights rank2 = makeExpert(8, 4, true);
        rank2.gate(0, 0) = 1.0;
        rank2.gate(1, 1) = 0.8;
        AlignmentOptions capOpts;
        capOpts.mode = AlignmentMode::WeightSpaceSvd;
        capOpts.maxRank = 6;
        const BasisAlignmentOperator capOp = fitWeightSpaceSvdAlignment(nzSmall, rank2, capOpts);
        assertTest(capOp.rank == 2 && capOp.outputRank == 2 && capOp.inputRank == 2 &&
                   capOp.inputLeft.cols() == 2 && capOp.inputRight.cols() == 2,
                   "fitWeightSpaceSvdAlignment caps subspace columns to effective numerical rank");

        // Large (> 384 subspace iteration path)
        const SwiGLUWeights nzLarge = makeExpert(400, 140, false);
        const SwiGLUWeights zLarge = makeExpert(400, 140, true);
        bool rejZeroLarge = false;
        try { fitWeightSpaceSvdAlignment(zLarge, nzLarge, svdOpts); } catch (...) { rejZeroLarge = true; }
        assertTest(rejZeroLarge, "Weight-space SVD rejects all-zero large (>384) weight matrix");
    }

    // 8. Regression: measureDenseNumericalRank discloses rankIsLowerBound & rankProbeCap when probing saturates
    {
        RowMat bigId = RowMat::Identity(1025, 1025);
        const DenseRankMeasurement rm = measureDenseNumericalRank(bigId);
        assertTest(rm.effectiveRank == 64 && rm.isLowerBound && rm.probeCap == 64,
                   QString("Expected probe cap disclosure (rank=64, isLowerBound=true, cap=64), got rank=%1 lb=%2 cap=%3")
                       .arg(rm.effectiveRank).arg(rm.isLowerBound).arg(rm.probeCap));

        // Low-rank large matrix (rank 5 < 64) should NOT set isLowerBound
        RowMat bigLowRank = RowMat::Zero(1025, 1025);
        for (int i = 0; i < 5; ++i) bigLowRank(i, i) = 1.0 + 0.1 * double(i);
        const DenseRankMeasurement rmLow = measureDenseNumericalRank(bigLowRank);
        assertTest(rmLow.effectiveRank == 5 && !rmLow.isLowerBound && rmLow.probeCap == 0,
                   "Non-saturated large dense matrix does not flag rankIsLowerBound");

        // Verify artifact serialization emits rankIsLowerBound / rankProbeCap when flagged
        BasisAlignmentOperator probeOp;
        probeOp.mode = AlignmentMode::WhitenedRidge;
        probeOp.srcHidden = 4;
        probeOp.tgtHidden = 4;
        probeOp.rank = 4;
        probeOp.outputRank = 4;
        probeOp.inputRank = 4;
        probeOp.calibrated = true;
        probeOp.basisCorrespondence = "verified-whitened-ridge";
        probeOp.inputMap = RowMat::Identity(4, 4);
        probeOp.outputMap = RowMat::Identity(4, 4);
        probeOp.ridge.lambda = 1e-2;
        probeOp.ridge.effectiveRank = 4;
        probeOp.ridge.outputEffectiveRank = 4;
        probeOp.ridge.inputEffectiveRank = 4;
        probeOp.ridge.rankIsLowerBound = true;
        probeOp.ridge.rankProbeCap = 64;

        AlignedExpertResult dummyRes;
        dummyRes.srcIntermediate = 2;
        dummyRes.aligned.hidden = 4;
        dummyRes.aligned.intermediate = 2;
        dummyRes.neuronMap = QVector<int>({0, 1});
        dummyRes.matchingMethod = "hungarian";
        dummyRes.matchedNeurons = 2;
        AlignmentOptions dummyOpts;
        const QJsonObject probeArtifact = buildBasisAlignmentArtifact(probeOp, dummyRes, dummyOpts);
        assertTest(probeArtifact["rankIsLowerBound"] == true && probeArtifact["rankProbeCap"].toInt() == 64 &&
                   probeArtifact["ridge"].toObject()["rankIsLowerBound"] == true &&
                   probeArtifact["ridge"].toObject()["rankProbeCap"].toInt() == 64,
                   "Artifact serializes rankIsLowerBound=true and rankProbeCap=64 when probe cap saturates");
    }
}

// Regression test: instrument read/write/SHA-256 byte totals across all four
// checkpoint write workflows so redundant whole-file passes cannot silently return.
void verifySinglePassStreaming(const QString& tmpPath) {
    QDir td(tmpPath);
    const QString ckpt = td.filePath("stream-4m.safetensors");
    const QString bindPath = td.filePath("stream-4m.binding.json");
    const int hidden = 32, inter = 64, experts = 6;
    const U64 embedElems = 1024ULL * 1024; // 4 MiB F32 embedding tensor
    auto makeF32 = [](U64 count, float scale, int seed) {
        QByteArray out(int(count * 4), Qt::Uninitialized);
        auto* p = reinterpret_cast<uchar*>(out.data());
        for (U64 i = 0; i < count; ++i) {
            float v = float(((i + seed * 17) % 97) - 48) * scale;
            quint32 bits;
            std::memcpy(&bits, &v, 4);
            qToLittleEndian<quint32>(bits, p + i * 4);
        }
        return out;
    };
    {
        QJsonObject header;
        U64 offset = 0;
        auto addMeta = [&](const QString& name, const QJsonArray& shape, U64 bytes) {
            header[name] = QJsonObject{
                {"dtype", "F32"},
                {"shape", shape},
                {"data_offsets", QJsonArray{double(offset), double(offset + bytes)}}
            };
            offset += bytes;
        };
        addMeta("model.embed_tokens.weight", QJsonArray{1024, 1024}, embedElems * 4);
        addMeta("model.layers.0.mlp.gate.weight", QJsonArray{experts, hidden}, U64(experts) * hidden * 4);
        for (int e = 0; e < experts; ++e) {
            QString p = QString("model.layers.0.mlp.experts.%1.").arg(e);
            addMeta(p + "gate_proj.weight", QJsonArray{inter, hidden}, U64(inter) * hidden * 4);
            addMeta(p + "up_proj.weight", QJsonArray{inter, hidden}, U64(inter) * hidden * 4);
            addMeta(p + "down_proj.weight", QJsonArray{hidden, inter}, U64(hidden) * inter * 4);
        }
        QByteArray hBytes = QJsonDocument(header).toJson(QJsonDocument::Compact);
        while (hBytes.size() % 8) hBytes.append(' ');
        QByteArray pre(8, '\0');
        qToLittleEndian<quint64>(U64(hBytes.size()), reinterpret_cast<uchar*>(pre.data()));
        QFile f(ckpt);
        assertTest(f.open(QIODevice::WriteOnly | QIODevice::Truncate), "open streaming regression fixture");
        assertTest(f.write(pre) == 8 && f.write(hBytes) == hBytes.size(), "write streaming fixture header");
        QByteArray embed = makeF32(embedElems, 0.01f, 1);
        assertTest(f.write(embed) == embed.size(), "write streaming fixture embedding");
        QByteArray router = makeF32(U64(experts) * hidden, 0.02f, 2);
        assertTest(f.write(router) == router.size(), "write streaming fixture router");
        for (int e = 0; e < experts; ++e) {
            QByteArray g = makeF32(U64(inter) * hidden, 0.01f, 10 + e * 3);
            QByteArray u = makeF32(U64(inter) * hidden, 0.01f, 11 + e * 3);
            QByteArray d = makeF32(U64(hidden) * inter, 0.01f, 12 + e * 3);
            assertTest(f.write(g) == g.size() && f.write(u) == u.size() && f.write(d) == d.size(), "write streaming fixture expert");
        }
        f.close();
    }
    const QString ckptSha = hashFile(ckpt);
    QJsonArray eids;
    for (int i = 0; i < experts; ++i) eids.append(i);
    QJsonObject bObj{
        {"schema", "weightlab.binding/2"},
        {"profile", "swiglu-v1"},
        {"checkpoint", "synthetic/stream-4m"},
        {"revision", "stream-r1"},
        {"sha256", ckptSha},
        {"basisSha256", QString(64, 'c')},
        {"layer", 0},
        {"expertIds", eids},
        {"topK", 2},
        {"hidden", hidden},
        {"intermediate", inter},
        {"precision", "F32"},
        {"layout", "split"},
        {"router", "softmax-topk-renorm"}
    };
    putNew(bindPath, QJsonDocument(bObj).toJson());
    const auto m = loadModel(ckpt);
    const auto b = readBinding(bindPath);
    const double fileBytes = double(m.fileBytes);

    // 1. exportExpertMoex: 1x full source read and 1x source SHA-256, 1x staged archive read
    const QString moexPath = td.filePath("stream-e0.moex");
    {
        IoMetrics met{};
        setIoMetrics(&met);
        const auto exp = exportExpertMoex(m, b, 0, moexPath);
        setIoMetrics(nullptr);
        const U64 srcRead = met.readByFile.value(QFileInfo(ckpt).absoluteFilePath());
        U64 stageRead = 0;
        for (auto it = met.readByFile.cbegin(); it != met.readByFile.cend(); ++it) {
            if (it.key().contains(".weightlab-stage-")) stageRead += it.value();
        }
        assertTest(double(srcRead) <= 1.05 * fileBytes, "exportExpertMoex must read source checkpoint once");
        assertTest(double(met.sha256Bytes) <= 1.15 * fileBytes, "exportExpertMoex must hash source checkpoint once");
        assertTest(stageRead >= exp.bytes && double(stageRead) <= 1.10 * double(exp.bytes), "exportExpertMoex must read staged archive once");
        assertTest(exp.fileHash == hashFile(moexPath), "exportExpertMoex single-pass archive SHA-256 matches file");
        assertTest(td.entryList({".weightlab-payload-*"}, QDir::Files | QDir::Hidden).isEmpty(), "exportExpertMoex cleans payload stage");
    }

    // 2. transferExpert staging: <= 3.05x disk I/O and <= 3.05x SHA-256
    const auto preview = transferExpert(moexPath, ckpt, b, 1);
    const QString transferOut = td.filePath("stream-transfer.safetensors");
    {
        IoMetrics met{};
        setIoMetrics(&met);
        const auto staged = transferExpert(moexPath, ckpt, b, 1, transferOut, preview.manifest);
        setIoMetrics(nullptr);
        assertTest(double(met.readBytes + met.writeBytes) <= 3.05 * fileBytes, "transferExpert staging exceeded 3.05x disk I/O");
        assertTest(double(met.sha256Bytes) <= 3.05 * fileBytes, "transferExpert staging exceeded 3.05x SHA-256");
        assertTest(staged.outputSha == hashFile(transferOut), "transferExpert single-pass output SHA-256 matches file");
        assertTest(staged.ranges.size() == preview.ranges.size(), "transferExpert staging preserves ranges");
        for (int i = 0; i < staged.ranges.size(); ++i) {
            assertTest(staged.ranges[i].before == preview.ranges[i].before && staged.ranges[i].after == preview.ranges[i].after,
                       "transferExpert staging range digests match preview");
        }
    }

    // 3. reindexSlots staging: <= 3.05x disk I/O and <= 3.05x SHA-256
    const auto rplan = reindexSlots(ckpt, b, 0, 4);
    const QString reindexOut = td.filePath("stream-reindex.safetensors");
    {
        IoMetrics met{};
        setIoMetrics(&met);
        const auto staged = reindexSlots(ckpt, b, 0, 4, reindexOut, rplan.review);
        setIoMetrics(nullptr);
        assertTest(double(met.readBytes + met.writeBytes) <= 3.05 * fileBytes, "reindexSlots staging exceeded 3.05x disk I/O");
        assertTest(double(met.sha256Bytes) <= 3.05 * fileBytes, "reindexSlots staging exceeded 3.05x SHA-256");
        assertTest(staged.outputSha == hashFile(reindexOut), "reindexSlots single-pass output SHA-256 matches file");
    }

    // 3b. stageCalibratedRouterRow staging: <= 3.05x disk I/O and <= 3.05x SHA-256
    const Tensor* gateT = nullptr;
    for (const auto& t : m.tensors) if (t.name == "model.layers.0.mlp.gate.weight") gateT = &t;
    assertTest(gateT != nullptr, "streaming fixture has router gate");
    const U64 rowBytes = U64(hidden) * 4;
    const QByteArray calRow = makeF32(U64(hidden), 0.03f, 99);
    QByteArray beforeRow;
    {
        QFile rf(ckpt);
        assertTest(rf.open(QIODevice::ReadOnly) && rf.seek(qint64(gateT->offset + 2 * rowBytes)), "seek streaming router row");
        beforeRow = rf.read(qint64(rowBytes));
        assertTest(U64(beforeRow.size()) == rowBytes, "read streaming router row");
    }
    const QJsonObject calReceipt{
        {"schema", "weightlab.router-calibration-receipt/1"},
        {"status", "calibrated"},
        {"routerUpdated", true},
        {"sourceSHA256", ckptSha},
        {"layerIndex", 0},
        {"targetExpertIndex", 2},
        {"routerTensorName", gateT->name},
        {"routerDtype", gateT->dtype},
        {"hiddenDim", hidden},
        {"sampleCount", 16},
        {"activationProvenance", "synthetic-streaming-fixture/v1"},
        {"ridgeLambda", 0.01},
        {"beforeRowSha256", QString::fromLatin1(QCryptographicHash::hash(beforeRow, QCryptographicHash::Sha256).toHex())},
        {"afterRowSha256", QString::fromLatin1(QCryptographicHash::hash(calRow, QCryptographicHash::Sha256).toHex())}
    };
    const auto calPlan = stageCalibratedRouterRow(ckpt, b, 2, calRow, calReceipt);
    const QString calOut = td.filePath("stream-calibrated-router.safetensors");
    {
        IoMetrics met{};
        setIoMetrics(&met);
        const auto staged = stageCalibratedRouterRow(ckpt, b, 2, calRow, calReceipt, calOut, calPlan.review);
        setIoMetrics(nullptr);
        assertTest(double(met.readBytes + met.writeBytes) <= 3.05 * fileBytes, "stageCalibratedRouterRow exceeded 3.05x disk I/O");
        assertTest(double(met.sha256Bytes) <= 3.05 * fileBytes, "stageCalibratedRouterRow exceeded 3.05x SHA-256");
        assertTest(staged.outputSha == hashFile(calOut), "stageCalibratedRouterRow single-pass output SHA-256 matches file");
    }

    // 4. materializeSet: <= 3.05x disk I/O, <= 3.05x SHA-256, no trailing source-shard re-read
    const QString s1Name = "stream-00001-of-00002.safetensors";
    const QString s2Name = "stream-00002-of-00002.safetensors";
    const U64 shardElems = 512ULL * 1024; // 2 MiB per shard -> 4 MiB total
    auto writeShard = [&](const QString& name, const QString& tname, int seed) {
        QJsonObject sh;
        const U64 bytes = shardElems * 4;
        sh[tname] = QJsonObject{{"dtype", "F32"}, {"shape", QJsonArray{512, 1024}}, {"data_offsets", QJsonArray{0.0, double(bytes)}}};
        QByteArray jb = QJsonDocument(sh).toJson(QJsonDocument::Compact);
        while (jb.size() % 8) jb.append(' ');
        QByteArray sp(8, '\0');
        qToLittleEndian<quint64>(U64(jb.size()), reinterpret_cast<uchar*>(sp.data()));
        QFile sf(td.filePath(name));
        assertTest(sf.open(QIODevice::WriteOnly | QIODevice::Truncate), "open streaming shard");
        QByteArray payload = makeF32(shardElems, 0.01f, seed);
        assertTest(sf.write(sp) == 8 && sf.write(jb) == jb.size() && sf.write(payload) == payload.size(), "write streaming shard");
        sf.close();
    };
    writeShard(s1Name, "part.a.weight", 31);
    writeShard(s2Name, "part.b.weight", 32);
    const QString idxPath = td.filePath("stream.safetensors.index.json");
    QJsonObject idx{
        {"metadata", QJsonObject{{"total_size", double(shardElems * 8)}}},
        {"weight_map", QJsonObject{{"part.a.weight", s1Name}, {"part.b.weight", s2Name}}}
    };
    putNew(idxPath, QJsonDocument(idx).toJson());
    const auto shardSet = loadModel(idxPath);
    const QString matOut = td.filePath("stream-materialized.safetensors");
    {
        IoMetrics met{};
        setIoMetrics(&met);
        const auto mat = materializeSet(shardSet, matOut);
        setIoMetrics(nullptr);
        const double totalBytes = double(shardSet.storageBytes);
        const U64 srcShardRead = met.readByFile.value(QFileInfo(td.filePath(s1Name)).absoluteFilePath())
                               + met.readByFile.value(QFileInfo(td.filePath(s2Name)).absoluteFilePath());
        U64 stageRead = 0;
        for (auto it = met.readByFile.cbegin(); it != met.readByFile.cend(); ++it) {
            if (it.key().contains(".weightlab-materialize-")) stageRead += it.value();
        }
        assertTest(double(srcShardRead) <= 1.05 * totalBytes, "materializeSet must read source shards once with no trailing re-read");
        assertTest(double(met.readBytes + met.writeBytes) <= 3.05 * totalBytes, "materializeSet exceeded 3.05x disk I/O");
        assertTest(double(met.sha256Bytes) <= 3.05 * totalBytes, "materializeSet exceeded 3.05x SHA-256 (must cut >= 40% from 5x)");
        assertTest(double(stageRead) <= 1.05 * totalBytes, "materializeSet must read staged single file once");
        assertTest(mat["outputSHA256"].toString() == hashFile(matOut), "materializeSet single-pass output SHA-256 matches file");
    }

    // 4b. exportBinaryPage: reports read, write, and SHA-256 bytes through IoMetrics
    const QString bpOut = td.filePath("stream-binary-page.safetensors");
    {
        BinaryPage page;
        page.index = 0;
        page.start = 0;
        page.before = binaryPageBytes(m, 0, 0);
        page.after = page.before;
        page.after[0] = char(page.after.at(0) ^ 1);
        page.destination = bpOut;
        IoMetrics met{};
        setIoMetrics(&met);
        exportBinaryPage(m, page, {});
        setIoMetrics(nullptr);
        assertTest(met.readBytes > 0 && met.writeBytes > 0 && met.sha256Bytes > 0, "exportBinaryPage must report non-zero IoMetrics totals");
        assertTest(double(met.readBytes + met.writeBytes) <= 3.05 * fileBytes, "exportBinaryPage exceeded 3.05x disk I/O");
        assertTest(double(met.sha256Bytes) <= 2.10 * fileBytes, "exportBinaryPage exceeded 2.10x SHA-256");
        assertTest(binaryPageBytes(loadModel(bpOut), 0, 0) == page.after, "exportBinaryPage wrote exact edited page");
    }

    // 5. Same-length external mutation with restored timestamp fails closed on both preview and staging
    const QString mutPath = td.filePath("stream-mutated.safetensors");
    putNew(mutPath, readBytes(ckpt));
    {
        QFile mf(mutPath);
        assertTest(mf.open(QIODevice::ReadWrite), "open mutated streaming fixture");
        const QDateTime oldTime = mf.fileTime(QFileDevice::FileModificationTime);
        const qint64 pos = qint64(m.headerBytes + 64); // inside protected embedding tensor
        assertTest(mf.seek(pos), "seek protected byte");
        QByteArray one = mf.read(1);
        one[0] = char(one[0] ^ 1);
        assertTest(mf.seek(pos) && mf.write(one) == 1 && mf.flush(), "mutate protected byte");
        mf.setFileTime(oldTime, QFileDevice::FileModificationTime);
        mf.close();
    }
    const QString badTransfer = td.filePath("bad-transfer.safetensors");
    bool failed = false;
    try { transferExpert(moexPath, mutPath, b, 1); } catch (const Error&) { failed = true; }
    assertTest(failed, "transferExpert preview still rejects mutated source");
    failed = false;
    try { transferExpert(moexPath, mutPath, b, 1, badTransfer, preview.manifest); } catch (const Error&) { failed = true; }
    assertTest(failed && !QFileInfo::exists(badTransfer) && td.entryList({".weightlab-transfer-*"}, QDir::Files | QDir::Hidden).isEmpty(),
               "transferExpert staging rejects same-length mutation and cleans temp stage");
    const QString badReindex = td.filePath("bad-reindex.safetensors");
    failed = false;
    try { reindexSlots(mutPath, b, 0, 4); } catch (const Error&) { failed = true; }
    assertTest(failed, "reindexSlots preview still rejects mutated source");
    failed = false;
    try { reindexSlots(mutPath, b, 0, 4, badReindex, rplan.review); } catch (const Error&) { failed = true; }
    assertTest(failed && !QFileInfo::exists(badReindex) && td.entryList({".weightlab-router-*"}, QDir::Files | QDir::Hidden).isEmpty(),
               "reindexSlots staging rejects same-length mutation and cleans temp stage");

    const QString badCal = td.filePath("bad-calibrated.safetensors");
    failed = false;
    try { stageCalibratedRouterRow(mutPath, b, 2, calRow, calReceipt); } catch (const Error&) { failed = true; }
    assertTest(failed, "stageCalibratedRouterRow preview still rejects mutated source");
    failed = false;
    try { stageCalibratedRouterRow(mutPath, b, 2, calRow, calReceipt, badCal, calPlan.review); } catch (const Error&) { failed = true; }
    assertTest(failed && !QFileInfo::exists(badCal) && td.entryList({".weightlab-router-row-*"}, QDir::Files | QDir::Hidden).isEmpty(),
               "stageCalibratedRouterRow staging rejects same-length mutation and cleans temp stage");

    // 6. Same-length mutation of an unrelated byte range during exportExpertMoex single-pass extraction fails closed
    const QString copyMutPath = td.filePath("stream-export-mutated.safetensors");
    putNew(copyMutPath, readBytes(ckpt));
    const auto copyMutModel = loadModel(copyMutPath);
    const QString badExport = td.filePath("bad-export.moex");
    bool mutatedDuringCopy = false;
    QString exportErr;
    failed = false;
    try {
        exportExpertMoex(copyMutModel, b, 0, badExport, [&](const QString& phase, U64, U64) {
            if (!mutatedDuringCopy && phase.startsWith("Checking ")) {
                QFile mf(copyMutPath);
                assertTest(mf.open(QIODevice::ReadWrite), "open export mutation fixture");
                const QDateTime oldTime = mf.fileTime(QFileDevice::FileModificationTime);
                const qint64 pos = qint64(copyMutModel.fileBytes - 16); // inside unrelated trailing expert
                assertTest(mf.seek(pos), "seek unrelated byte during export extraction");
                QByteArray one = mf.read(1);
                assertTest(one.size() == 1, "read unrelated byte during export extraction");
                one[0] = char(one[0] ^ 1);
                assertTest(mf.seek(pos) && mf.write(one) == 1 && mf.flush(), "mutate unrelated byte during export extraction");
                mf.setFileTime(oldTime, QFileDevice::FileModificationTime);
                mf.close();
                mutatedDuringCopy = true;
            }
            return true;
        });
    } catch (const Error& err) {
        failed = true;
        exportErr = QString::fromUtf8(err.what());
    }
    assertTest(mutatedDuringCopy && failed && exportErr.contains("Checkpoint digest does not match binding")
               && !QFileInfo::exists(badExport)
               && td.entryList({".weightlab-stage-*", ".weightlab-payload-*"}, QDir::Files | QDir::Hidden).isEmpty(),
               "exportExpertMoex detects same-length unrelated mutation during single-pass extraction and cleans temp stages");

    // 7. Non-sequential materializeSet (out-of-order tensors across shards) still eliminates trailing shard re-read
    const QString ns1 = "nonseq-00001-of-00002.safetensors";
    const QString ns2 = "nonseq-00002-of-00002.safetensors";
    writeShard(ns1, "part.z.weight", 41);
    writeShard(ns2, "part.a.weight", 42);
    const QString nsIdxPath = td.filePath("nonseq.safetensors.index.json");
    putNew(nsIdxPath, QJsonDocument(QJsonObject{
        {"metadata", QJsonObject{{"total_size", double(shardElems * 8)}}},
        {"weight_map", QJsonObject{{"part.z.weight", ns1}, {"part.a.weight", ns2}}}
    }).toJson());
    const auto nsSet = loadModel(nsIdxPath);
    const QString nsOut = td.filePath("nonseq-materialized.safetensors");
    {
        IoMetrics met{};
        setIoMetrics(&met);
        const auto mat = materializeSet(nsSet, nsOut);
        setIoMetrics(nullptr);
        const double totalBytes = double(nsSet.storageBytes);
        const U64 srcShardRead = met.readByFile.value(QFileInfo(td.filePath(ns1)).absoluteFilePath())
                               + met.readByFile.value(QFileInfo(td.filePath(ns2)).absoluteFilePath());
        assertTest(double(srcShardRead) <= 1.05 * totalBytes, "non-sequential materializeSet must read source shards once");
        assertTest(double(met.readBytes + met.writeBytes) <= 3.05 * totalBytes, "non-sequential materializeSet exceeded 3.05x disk I/O");
        assertTest(mat["outputSHA256"].toString() == hashFile(nsOut), "non-sequential materializeSet output SHA-256 matches file");
    }

    // 8. Tampered staged bytes during readback fail closed and clean up temp stages
    {
        const QString badStageCal = td.filePath("tampered-stage-cal.safetensors");
        bool tamperedStage = false;
        failed = false;
        try {
            stageCalibratedRouterRow(ckpt, b, 2, calRow, calReceipt, badStageCal, calPlan.review,
                [&](const QString& phase, U64, U64) {
                    if (!tamperedStage && phase == "Verifying untouched bytes") {
                        const auto stages = td.entryList({".weightlab-router-row-*"}, QDir::Files | QDir::Hidden);
                        assertTest(!stages.isEmpty(), "router row stage file exists during readback");
                        QFile sf(td.filePath(stages.first()));
                        assertTest(sf.open(QIODevice::ReadWrite) && sf.seek(qint64(m.fileBytes - 8)), "open router row stage for tamper");
                        QByteArray one = sf.read(1);
                        one[0] = char(one[0] ^ 1);
                        assertTest(sf.seek(qint64(m.fileBytes - 8)) && sf.write(one) == 1 && sf.flush(), "tamper router row stage byte");
                        sf.close();
                        tamperedStage = true;
                    }
                    return true;
                });
        } catch (const Error&) {
            failed = true;
        }
        assertTest(tamperedStage && failed && !QFileInfo::exists(badStageCal)
                   && td.entryList({".weightlab-router-row-*"}, QDir::Files | QDir::Hidden).isEmpty(),
                   "stageCalibratedRouterRow rejects tampered staged bytes and cleans temp stage");
    }
    {
        const QString badStageMat = td.filePath("tampered-stage-mat.safetensors");
        bool tamperedStage = false;
        failed = false;
        try {
            materializeSet(shardSet, badStageMat, [&](const QString& phase, U64, U64) {
                if (!tamperedStage && phase == "Checking all output payloads") {
                    const auto stages = td.entryList({".weightlab-materialize-*"}, QDir::Files | QDir::Hidden);
                    assertTest(!stages.isEmpty(), "materialize stage file exists during readback");
                    QFile sf(td.filePath(stages.first()));
                    assertTest(sf.open(QIODevice::ReadWrite), "open materialize stage for tamper");
                    const qint64 pos = sf.size() - 8;
                    assertTest(sf.seek(pos), "seek materialize stage tail");
                    QByteArray one = sf.read(1);
                    one[0] = char(one[0] ^ 1);
                    assertTest(sf.seek(pos) && sf.write(one) == 1 && sf.flush(), "tamper materialize stage byte");
                    sf.close();
                    tamperedStage = true;
                }
                return true;
            });
        } catch (const Error&) {
            failed = true;
        }
        assertTest(tamperedStage && failed && !QFileInfo::exists(badStageMat)
                   && td.entryList({".weightlab-materialize-*"}, QDir::Files | QDir::Hidden).isEmpty(),
                   "materializeSet rejects tampered staged bytes and cleans temp stage");
    }

    // 9. All five native workflows accept sparse checkpoints > 4 GiB and reject tampered > 4 GiB inputs
    {
        constexpr U64 FourGiB = 4ULL * 1024 * 1024 * 1024;
        const U64 bigEmbedBytes = FourGiB; // 4 GiB sparse F32 tensor -> total file > 4 GiB
        const int bh = 8, bi = 16, be = 4;
        const QString bigCkpt = td.filePath("sparse-over-4gib.safetensors");
        U64 bigHeaderBytes = 0;
        U64 bigRouterOffset = 0;
        {
            QJsonObject header;
            U64 offset = 0;
            auto addMeta = [&](const QString& name, const QJsonArray& shape, U64 bytes) {
                header[name] = QJsonObject{
                    {"dtype", "F32"},
                    {"shape", shape},
                    {"data_offsets", QJsonArray{double(offset), double(offset + bytes)}}
                };
                offset += bytes;
            };
            addMeta("model.embed_tokens.weight", QJsonArray{1024, 1048576}, bigEmbedBytes);
            const U64 routerRel = offset;
            addMeta("model.layers.0.mlp.gate.weight", QJsonArray{be, bh}, U64(be) * bh * 4);
            for (int e = 0; e < be; ++e) {
                QString p = QString("model.layers.0.mlp.experts.%1.").arg(e);
                addMeta(p + "gate_proj.weight", QJsonArray{bi, bh}, U64(bi) * bh * 4);
                addMeta(p + "up_proj.weight", QJsonArray{bi, bh}, U64(bi) * bh * 4);
                addMeta(p + "down_proj.weight", QJsonArray{bh, bi}, U64(bh) * bi * 4);
            }
            QByteArray hBytes = QJsonDocument(header).toJson(QJsonDocument::Compact);
            while (hBytes.size() % 8) hBytes.append(' ');
            bigHeaderBytes = 8 + U64(hBytes.size());
            bigRouterOffset = bigHeaderBytes + routerRel;
            QByteArray pre(8, '\0');
            qToLittleEndian<quint64>(U64(hBytes.size()), reinterpret_cast<uchar*>(pre.data()));
            QFile f(bigCkpt);
            assertTest(f.open(QIODevice::WriteOnly | QIODevice::Truncate), "open >4 GiB sparse checkpoint");
            assertTest(f.write(pre) == 8 && f.write(hBytes) == hBytes.size(), "write >4 GiB header");
            assertTest(f.resize(qint64(bigHeaderBytes + offset)), "allocate >4 GiB sparse checkpoint");
            assertTest(f.seek(qint64(bigRouterOffset)), "seek beyond 4 GiB boundary");
            QByteArray router = makeF32(U64(be) * bh, 0.02f, 3);
            assertTest(f.write(router) == router.size(), "write >4 GiB router");
            for (int e = 0; e < be; ++e) {
                QByteArray g = makeF32(U64(bi) * bh, 0.01f, 20 + e * 3);
                QByteArray u = makeF32(U64(bi) * bh, 0.01f, 21 + e * 3);
                QByteArray d = makeF32(U64(bh) * bi, 0.01f, 22 + e * 3);
                assertTest(f.write(g) == g.size() && f.write(u) == u.size() && f.write(d) == d.size(), "write >4 GiB expert");
            }
            f.close();
        }
        const auto bigModel = loadModel(bigCkpt);
        assertTest(bigModel.fileBytes > FourGiB && bigRouterOffset > FourGiB, "synthetic checkpoint exceeds 4 GiB");
        const bool full4GiB = qEnvironmentVariableIsSet("WEIGHTLAB_FULL_4GIB_TEST");
        const QString bigSha = full4GiB ? hashFile(bigCkpt) : QString(64, 'a');
        QJsonArray bigEids;
        for (int i = 0; i < be; ++i) bigEids.append(i);
        Binding bigBind;
        bigBind.source = QJsonObject{
            {"schema", "weightlab.binding/2"},
            {"profile", "swiglu-v1"},
            {"checkpoint", "synthetic/sparse-over-4gib"},
            {"revision", "r1"},
            {"sha256", bigSha},
            {"basisSha256", QString(64, 'e')},
            {"layer", 0},
            {"expertIds", bigEids},
            {"topK", 2},
            {"hidden", bh},
            {"intermediate", bi},
            {"precision", "F32"},
            {"layout", "split"},
            {"router", "softmax-topk-renorm"}
        };
        bigBind.sha = bigSha;
        bigBind.precision = "F32";
        bigBind.layout = "split";
        bigBind.layer = 0;
        bigBind.hidden = bh;
        bigBind.intermediate = bi;
        bigBind.count = be;

        // 9a. exportExpertMoex > 4 GiB
        const QString bigMoex = td.filePath("sparse-over-4gib-e0.moex");
        if (full4GiB) {
            const auto bigExp = exportExpertMoex(bigModel, bigBind, 0, bigMoex);
            assertTest(bigExp.chunks == 3 && loadModel(bigMoex).verifiedArchive, "exportExpertMoex succeeds on >4 GiB checkpoint");
        } else {
            bool reachedVerify = false, cancelled = false;
            try {
                exportExpertMoex(bigModel, bigBind, 0, bigMoex, [&](const QString& phase, U64, U64) {
                    if (phase == "Verifying bound input") { reachedVerify = true; return false; }
                    return true;
                });
            } catch (const Error& err) {
                cancelled = QString::fromUtf8(err.what()).contains("Cancelled");
            }
            assertTest(reachedVerify && cancelled && !QFileInfo::exists(bigMoex)
                       && td.entryList({".weightlab-stage-*", ".weightlab-payload-*"}, QDir::Files | QDir::Hidden).isEmpty(),
                       "exportExpertMoex accepts >4 GiB checkpoint and cleans stages on cancel");
        }

        // 9b. reindexSlots > 4 GiB (reads router & expert tensors at >4 GiB offsets, passes 64-bit limit)
        {
            const QString bigReindexOut = td.filePath("sparse-over-4gib-reindex.safetensors");
            QString errMsg;
            try {
                reindexSlots(bigCkpt, bigBind, 0, 2, bigReindexOut, QString(64, '0'));
            } catch (const Error& err) {
                errMsg = QString::fromUtf8(err.what());
            }
            assertTest(errMsg.contains("Router plan changed"),
                       "reindexSlots accepts >4 GiB checkpoint and reads >4 GiB slots before review check");
        }

        // 9c. stageCalibratedRouterRow > 4 GiB (reads router row at >4 GiB offset, validates receipt, passes 64-bit limit)
        {
            const U64 bigRowBytes = U64(bh) * 4;
            const QByteArray bigCalRow = makeF32(U64(bh), 0.04f, 77);
            QByteArray bigBeforeRow;
            {
                QFile rf(bigCkpt);
                assertTest(rf.open(QIODevice::ReadOnly) && rf.seek(qint64(bigRouterOffset + 2 * bigRowBytes)), "seek >4 GiB router row");
                bigBeforeRow = rf.read(qint64(bigRowBytes));
                assertTest(U64(bigBeforeRow.size()) == bigRowBytes, "read >4 GiB router row");
            }
            const QJsonObject bigCalReceipt{
                {"schema", "weightlab.router-calibration-receipt/1"},
                {"status", "calibrated"},
                {"routerUpdated", true},
                {"sourceSHA256", bigSha},
                {"layerIndex", 0},
                {"targetExpertIndex", 2},
                {"routerTensorName", "model.layers.0.mlp.gate.weight"},
                {"routerDtype", "F32"},
                {"hiddenDim", bh},
                {"sampleCount", 8},
                {"activationProvenance", "synthetic-over-4gib/v1"},
                {"ridgeLambda", 0.01},
                {"beforeRowSha256", QString::fromLatin1(QCryptographicHash::hash(bigBeforeRow, QCryptographicHash::Sha256).toHex())},
                {"afterRowSha256", QString::fromLatin1(QCryptographicHash::hash(bigCalRow, QCryptographicHash::Sha256).toHex())}
            };
            const QString bigCalOut = td.filePath("sparse-over-4gib-cal.safetensors");
            QString errMsg;
            try {
                stageCalibratedRouterRow(bigCkpt, bigBind, 2, bigCalRow, bigCalReceipt, bigCalOut, QString(64, '0'));
            } catch (const Error& err) {
                errMsg = QString::fromUtf8(err.what());
            }
            assertTest(errMsg.contains("Router calibration plan changed"),
                       "stageCalibratedRouterRow accepts >4 GiB checkpoint and validates >4 GiB row receipt");
        }

        // 9d. transferExpert > 4 GiB (passes 64-bit limit and reaches witness/streaming on >4 GiB target)
        {
            const QString bigTransferOut = td.filePath("sparse-over-4gib-transfer.safetensors");
            const auto smallMoexModel = loadModel(moexPath);
            QString errMsg;
            try {
                transferExpert(moexPath, bigCkpt, bigBind, 1, bigTransferOut, smallMoexModel.manifestHash);
            } catch (const Error& err) {
                errMsg = QString::fromUtf8(err.what());
            }
            assertTest(!errMsg.contains("4 GiB") && !errMsg.contains("64-bit JSON") && errMsg.contains("Different basis"),
                       "transferExpert accepts >4 GiB target past size limit into contract check");
            if (full4GiB) {
                const auto bigMoexModel = loadModel(bigMoex);
                bool reachedCopy = false, cancelled = false;
                try {
                    transferExpert(bigMoex, bigCkpt, bigBind, 1, bigTransferOut, bigMoexModel.manifestHash,
                        [&](const QString& phase, U64, U64) {
                            if (phase == "Copying protected bytes") { reachedCopy = true; return false; }
                            return true;
                        });
                } catch (const Error& err) {
                    cancelled = QString::fromUtf8(err.what()).contains("Cancelled");
                }
                assertTest(reachedCopy && cancelled, "transferExpert verifies >4 GiB witness and starts streaming copy");
            }
        }

        if (full4GiB) {
            // Tamper 1 byte beyond 4 GiB and verify fail-closed rejection
            QFile mf(bigCkpt);
            assertTest(mf.open(QIODevice::ReadWrite) && mf.seek(qint64(bigModel.fileBytes - 4)), "seek >4 GiB tail");
            QByteArray one = mf.read(1);
            one[0] = char(one[0] ^ 1);
            assertTest(mf.seek(qint64(bigModel.fileBytes - 4)) && mf.write(one) == 1 && mf.flush(), "tamper >4 GiB tail");
            mf.close();
            bool rejected = false;
            try { exportExpertMoex(loadModel(bigCkpt), bigBind, 0, td.filePath("bad-over-4gib.moex")); } catch (const Error&) { rejected = true; }
            assertTest(rejected, "exportExpertMoex rejects tampered >4 GiB checkpoint");
        }
        QFile::remove(bigCkpt);

        // 9e. materializeSet > 4 GiB (2 sparse shards totaling > 4 GiB, verify limit accepted and streaming begins cleanly)
        const QString bs1 = "big-00001-of-00002.safetensors";
        const QString bs2 = "big-00002-of-00002.safetensors";
        const U64 halfOver = (FourGiB / 2) + 4096ULL; // 2 GiB + 4 KiB each -> > 4 GiB total
        auto writeSparseShard = [&](const QString& name, const QString& tname) {
            QJsonObject sh;
            sh[tname] = QJsonObject{{"dtype", "U8"}, {"shape", QJsonArray{double(halfOver)}}, {"data_offsets", QJsonArray{0.0, double(halfOver)}}};
            QByteArray jb = QJsonDocument(sh).toJson(QJsonDocument::Compact);
            while (jb.size() % 8) jb.append(' ');
            QByteArray sp(8, '\0');
            qToLittleEndian<quint64>(U64(jb.size()), reinterpret_cast<uchar*>(sp.data()));
            QFile sf(td.filePath(name));
            assertTest(sf.open(QIODevice::WriteOnly | QIODevice::Truncate), "open >4 GiB sparse shard");
            assertTest(sf.write(sp) == 8 && sf.write(jb) == jb.size(), "write >4 GiB sparse shard header");
            assertTest(sf.resize(qint64(8 + U64(jb.size()) + halfOver)), "allocate >4 GiB sparse shard");
            sf.close();
        };
        writeSparseShard(bs1, "big.a.weight");
        writeSparseShard(bs2, "big.b.weight");
        const QString bigIdx = td.filePath("big.safetensors.index.json");
        putNew(bigIdx, QJsonDocument(QJsonObject{
            {"metadata", QJsonObject{{"total_size", double(halfOver * 2)}}},
            {"weight_map", QJsonObject{{"big.a.weight", bs1}, {"big.b.weight", bs2}}}
        }).toJson());
        const auto bigSet = loadModel(bigIdx);
        assertTest(bigSet.fileBytes > FourGiB && bigSet.storageBytes > FourGiB, "sparse shard set exceeds 4 GiB");
        const QString bigMatOut = td.filePath("big-materialized.safetensors");
        bool reachedCopy = false;
        bool matCancelled = false;
        try {
            materializeSet(bigSet, bigMatOut, [&](const QString& phase, U64, U64) {
                if (phase.startsWith("Copying shard")) {
                    reachedCopy = true;
                    return false; // cancel after proving >4 GiB limit, header, and output allocation succeeded
                }
                return true;
            });
        } catch (const Error& err) {
            matCancelled = QString::fromUtf8(err.what()).contains("Cancelled");
        }
        assertTest(reachedCopy && matCancelled && !QFileInfo::exists(bigMatOut)
                   && td.entryList({".weightlab-materialize-*"}, QDir::Files | QDir::Hidden).isEmpty(),
                   "materializeSet accepts >4 GiB shard set, initializes >4 GiB output, and cleans stage on cancel");
        QFile::remove(td.filePath(bs1));
        QFile::remove(td.filePath(bs2));
    }
}

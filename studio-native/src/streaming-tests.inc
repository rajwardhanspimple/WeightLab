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

    // 1. exportExpertMoex: 2x full source read (pre-copy verify + post-copy consistency recheck), 1x staged archive read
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
        assertTest(double(srcRead) <= 2.05 * fileBytes, "exportExpertMoex must not exceed 2x full source read");
        assertTest(stageRead >= exp.bytes && double(stageRead) <= 1.10 * double(exp.bytes), "exportExpertMoex must read staged archive once");
        assertTest(exp.fileHash == hashFile(moexPath), "exportExpertMoex single-pass archive SHA-256 matches file");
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

    // 4. materializeSet: <= 4.05x disk I/O and single staged readback pass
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
        U64 stageRead = 0;
        for (auto it = met.readByFile.cbegin(); it != met.readByFile.cend(); ++it) {
            if (it.key().contains(".weightlab-materialize-")) stageRead += it.value();
        }
        assertTest(double(met.readBytes + met.writeBytes) <= 4.05 * totalBytes, "materializeSet exceeded 4.05x disk I/O");
        assertTest(double(stageRead) <= 1.05 * totalBytes, "materializeSet must read staged single file once");
        assertTest(mat["outputSHA256"].toString() == hashFile(matOut), "materializeSet single-pass output SHA-256 matches file");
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

    // 6. Same-length mutation of an unrelated byte range during exportExpertMoex copying fails closed
    const QString copyMutPath = td.filePath("stream-export-mutated.safetensors");
    putNew(copyMutPath, readBytes(ckpt));
    const auto copyMutModel = loadModel(copyMutPath);
    const QString badExport = td.filePath("bad-export.moex");
    bool mutatedDuringCopy = false;
    QString exportErr;
    failed = false;
    try {
        exportExpertMoex(copyMutModel, b, 0, badExport, [&](const QString& phase, U64, U64) {
            if (!mutatedDuringCopy && phase.startsWith("Copying ")) {
                QFile mf(copyMutPath);
                assertTest(mf.open(QIODevice::ReadWrite), "open export mutation fixture");
                const QDateTime oldTime = mf.fileTime(QFileDevice::FileModificationTime);
                const qint64 pos = qint64(copyMutModel.headerBytes + 64); // inside unrelated embedding tensor
                assertTest(mf.seek(pos), "seek unrelated byte during export copy");
                QByteArray one = mf.read(1);
                assertTest(one.size() == 1, "read unrelated byte during export copy");
                one[0] = char(one[0] ^ 1);
                assertTest(mf.seek(pos) && mf.write(one) == 1 && mf.flush(), "mutate unrelated byte during export copy");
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
    assertTest(mutatedDuringCopy && failed && exportErr.contains("Source changed during copy")
               && !QFileInfo::exists(badExport)
               && td.entryList({".weightlab-stage-*"}, QDir::Files | QDir::Hidden).isEmpty(),
               "exportExpertMoex detects same-length unrelated mutation during copying and cleans temp stage");
}

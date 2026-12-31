// Comprehensive verification for:
// 1) Sharded CoW transferExpert & reindexSlots (including > 4 GiB total checkpoint size)
// 2) Packed 3D gate_up_proj + down_proj across shard boundaries (Qwen & Granite layouts)
// 3) Scale-aware FP4/NVFP4 and MXFP4 decode/re-encode staging without silent float promotion
// 4) Cross-architecture translated-swiglu-v1 expert transfer without target witness slot
// 5) Security guardrails (symlink rejection, no in-place overwrite)

static void writeSafetensorsFile(const QString& path, const QJsonObject& header, const QByteArray& payload) {
    QByteArray h = QJsonDocument(header).toJson(QJsonDocument::Compact);
    QByteArray pre(8, '\0');
    qToLittleEndian<quint64>(quint64(h.size()), reinterpret_cast<uchar*>(pre.data()));
    putNew(path, pre + h + payload);
}

static void writeSparseSafetensorsFile(const QString& path, const QString& tensorName, U64 numBytes) {
    QJsonObject header;
    header[tensorName] = QJsonObject{
        {"dtype", "U8"},
        {"shape", QJsonArray{double(numBytes)}},
        {"data_offsets", QJsonArray{0, double(numBytes)}}
    };
    QByteArray h = QJsonDocument(header).toJson(QJsonDocument::Compact);
    QByteArray pre(8, '\0');
    qToLittleEndian<quint64>(quint64(h.size()), reinterpret_cast<uchar*>(pre.data()));
    QFile f(path);
    assertTest(f.open(QIODevice::WriteOnly | QIODevice::NewOnly), "create sparse shard: " + path);
    assertTest(f.write(pre) == 8 && f.write(h) == h.size(), "write sparse shard header");
    const qint64 total = qint64(8) + qint64(h.size()) + qint64(numBytes);
    assertTest(f.resize(total), "resize sparse shard to >2 GiB");
    assertTest(f.flush(), "flush sparse shard");
    f.close();
}

static QString writeShardIndex(const QString& dir, const QJsonObject& weightMap, U64 totalSize) {
    QString p = QDir(dir).filePath("model.safetensors.index.json");
    putNew(p, QJsonDocument(QJsonObject{
        {"metadata", QJsonObject{{"total_size", double(totalSize)}}},
        {"weight_map", weightMap}
    }).toJson(QJsonDocument::Compact));
    return p;
}

static QByteArray makeF32Pattern(int count, float base, float step) {
    QByteArray out(count * 4, '\0');
    for (int i = 0; i < count; ++i) {
        float v = base + step * float((i % 19) - 9);
        quint32 bits = 0;
        std::memcpy(&bits, &v, 4);
        qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(out.data() + i * 4));
    }
    return out;
}

static QByteArray makeBf16Zero(int count) {
    return QByteArray(count * 2, '\0');
}

static void verifyShardedCoW(const QDir& fd, const QString& tmp) {
    QDir root(tmp);

    // =========================================================================
    // Test 1: > 4 GiB Multi-Shard CoW transferExpert + No-Overwrite Guardrail
    // =========================================================================
    {
        const QString srcDir = root.filePath("sharded-over-4g");
        assertTest(QDir().mkpath(srcDir), "mkpath sharded-over-4g");
        const U64 bigShardPayload = 2200000000ULL; // ~2.05 GiB each -> > 4.1 GiB total
        const QString s1 = "model-00001-of-00003.safetensors";
        const QString s2 = "model-00002-of-00003.safetensors";
        const QString s3 = "model-00003-of-00003.safetensors";
        writeSparseSafetensorsFile(QDir(srcDir).filePath(s1), "pad.shard1.weight", bigShardPayload);
        writeSparseSafetensorsFile(QDir(srcDir).filePath(s2), "pad.shard2.weight", bigShardPayload);

        const QString smallPath = fd.filePath("small.safetensors");
        const auto smallModel = loadModel(smallPath);
        const auto smallRaw = readBytes(smallPath);
        QJsonObject h3, wmap;
        wmap["pad.shard1.weight"] = s1;
        wmap["pad.shard2.weight"] = s2;
        QByteArray p3;
        for (const auto& t : smallModel.tensors) {
            QJsonArray dims;
            for (auto d : t.shape) dims.append(double(d));
            const int start = p3.size();
            p3 += smallRaw.mid(int(t.offset), int(t.bytes));
            h3[t.name] = QJsonObject{{"dtype", t.dtype}, {"shape", dims}, {"data_offsets", QJsonArray{start, p3.size()}}};
            wmap[t.name] = s3;
        }
        writeSafetensorsFile(QDir(srcDir).filePath(s3), h3, p3);
        const U64 totalStorage = bigShardPayload * 2ULL + smallModel.storageBytes;
        const QString idxPath = writeShardIndex(srcDir, wmap, totalStorage);

        // Verify model loads and exceeds 4 GiB
        const auto loaded = loadModel(idxPath);
        assertTest(loaded.shards.size() == 3 && loaded.storageBytes > (4ULL * 1024ULL * 1024ULL * 1024ULL), "sharded fixture exceeds 4 GiB");

        Binding b = readBinding(fd.filePath("small.binding.json"));
        b.sha = hashFile(idxPath);
        b.source["sha256"] = b.sha;

        const QString archivePath = fd.filePath("small-e0.moex");
        const auto preview = transferExpert(archivePath, srcDir, b, 2);
        assertTest(preview.allowed && preview.sharded, "over-4GiB sharded transfer preview allowed");
        assertTest(preview.ranges.size() == 3, "3 role ranges planned");
        assertTest(preview.reason.contains("Target index SHA-256 verified against binding")
                   && preview.reason.contains("untouched shards are not whole-file SHA-256 verified"),
                   "same-lineage sharded transfer preview discloses index-only vs full-shard verification scope");

        const QString outDir = root.filePath("sharded-over-4g-out");
        const auto staged = transferExpert(archivePath, srcDir, b, 2, outDir, preview.manifest);
        assertTest(staged.allowed && staged.sharded && staged.shardReceipts.size() == 3, "over-4GiB sharded CoW transfer succeeded");

        // Verify output loads cleanly and untouched shards are hard-linked on POSIX
        const auto outModel = loadModel(QDir(outDir).filePath("model.safetensors.index.json"));
        assertTest(outModel.shards.size() == 3 && outModel.storageBytes == totalStorage, "output sharded model matches total size");
#ifndef Q_OS_WIN
        struct stat stSrc{}, stDst{};
        assertTest(::stat(QDir(srcDir).filePath(s1).toLocal8Bit().constData(), &stSrc) == 0 &&
                   ::stat(QDir(outDir).filePath(s1).toLocal8Bit().constData(), &stDst) == 0, "stat untouched shard 1");
        assertTest(stSrc.st_ino == stDst.st_ino && stSrc.st_dev == stDst.st_dev, "untouched shard 1 is CoW hard-linked");
        assertTest(::stat(QDir(srcDir).filePath(s3).toLocal8Bit().constData(), &stSrc) == 0 &&
                   ::stat(QDir(outDir).filePath(s3).toLocal8Bit().constData(), &stDst) == 0, "stat modified shard 3");
        assertTest(stSrc.st_ino != stDst.st_ino, "modified shard 3 is a new file (CoW, original untouched)");
#endif
        // Verify original shard 3 is completely untouched
        assertTest(hashFile(QDir(srcDir).filePath(s3)) != hashFile(QDir(outDir).filePath(s3)), "modified shard changed vs original");
        assertTest(hashFile(idxPath) == b.sha, "original index untouched");

        // Guardrail: refusing to overwrite existing destination directory
        bool refusedOverwrite = false;
        try {
            transferExpert(archivePath, srcDir, b, 2, outDir, preview.manifest);
        } catch (const Error&) {
            refusedOverwrite = true;
        }
        assertTest(refusedOverwrite, "existing sharded destination directory refused without overwrite");

        // Clean up the sparse 4 GiB files immediately to keep /tmp tidy
        QDir(srcDir).removeRecursively();
        QDir(outDir).removeRecursively();
    }

    // =========================================================================
    // Test 2: Packed 3D gate_up_proj + down_proj Across Shard Boundaries
    //         (Qwen mlp.experts.gate_up_proj & Granite block_sparse_moe)
    // =========================================================================
    {
        const QString repackedPath = fd.filePath("repacked.safetensors");
        const auto repackedModel = loadModel(repackedPath);
        const auto repackedRaw = readBytes(repackedPath);
        QMap<QString, Tensor> ts;
        for (const auto& t : repackedModel.tensors) ts[t.name] = t;
        const auto gateT = ts["model.layers.0.mlp.experts.gate_proj.weight"];
        const auto upT = ts["model.layers.0.mlp.experts.up_proj.weight"];
        const auto downT = ts["model.layers.0.mlp.experts.down_proj.weight"];
        const auto routerT = ts["model.layers.0.mlp.gate.weight"];
        const int stride = 192; // 8*6*4
        QByteArray fusedGateUp;
        for (int s = 0; s < 6; ++s) {
            fusedGateUp += repackedRaw.mid(int(gateT.offset) + s * stride, stride);
            fusedGateUp += repackedRaw.mid(int(upT.offset) + s * stride, stride);
        }

        // Qwen-style 3-shard packed 3D checkpoint
        const QString qwenDir = root.filePath("qwen-fused-3shard");
        assertTest(QDir().mkpath(qwenDir), "mkpath qwen-fused-3shard");
        const QString f1 = "model-00001-of-00003.safetensors";
        const QString f2 = "model-00002-of-00003.safetensors";
        const QString f3 = "model-00003-of-00003.safetensors";

        QJsonObject h1{{"model.layers.0.mlp.experts.gate_up_proj", QJsonObject{
            {"dtype", "F32"}, {"shape", QJsonArray{6, 16, 6}}, {"data_offsets", QJsonArray{0, fusedGateUp.size()}}}}};
        QJsonObject h2{{"model.layers.0.mlp.experts.down_proj", QJsonObject{
            {"dtype", "F32"}, {"shape", QJsonArray{6, 6, 8}}, {"data_offsets", QJsonArray{0, int(downT.bytes)}}}}};
        QJsonObject h3{{"model.layers.0.mlp.gate.weight", QJsonObject{
            {"dtype", "F32"}, {"shape", QJsonArray{6, 6}}, {"data_offsets", QJsonArray{0, int(routerT.bytes)}}}}};
        writeSafetensorsFile(QDir(qwenDir).filePath(f1), h1, fusedGateUp);
        writeSafetensorsFile(QDir(qwenDir).filePath(f2), h2, repackedRaw.mid(int(downT.offset), int(downT.bytes)));
        writeSafetensorsFile(QDir(qwenDir).filePath(f3), h3, repackedRaw.mid(int(routerT.offset), int(routerT.bytes)));

        QJsonObject wmap{
            {"model.layers.0.mlp.experts.gate_up_proj", f1},
            {"model.layers.0.mlp.experts.down_proj", f2},
            {"model.layers.0.mlp.gate.weight", f3}
        };
        const U64 totalBytes = U64(fusedGateUp.size()) + downT.bytes + routerT.bytes;
        const QString qwenIdx = writeShardIndex(qwenDir, wmap, totalBytes);

        Binding qb = readBinding(fd.filePath("repacked.binding.json"));
        qb.layout = "fused";
        qb.source["layout"] = "fused";
        qb.sha = hashFile(qwenIdx);
        qb.source["sha256"] = qb.sha;

        // Transfer small-e0.moex into slot 3 across shards 1 & 2 (shard 3 router untouched)
        const QString archivePath = fd.filePath("small-e0.moex");
        const auto qPlan = transferExpert(archivePath, qwenDir, qb, 3);
        assertTest(qPlan.allowed && qPlan.sharded && qPlan.ranges.size() == 3, "Qwen fused cross-shard transfer planned");
        const QString qwenTransferOut = root.filePath("qwen-fused-transfer-out");
        const auto qStaged = transferExpert(archivePath, qwenDir, qb, 3, qwenTransferOut, qPlan.manifest);
        assertTest(qStaged.allowed && qStaged.shardReceipts.size() == 3, "Qwen fused cross-shard transfer staged");
        assertTest(hashFile(QDir(qwenDir).filePath(f3)) == hashFile(QDir(qwenTransferOut).filePath(f3)), "router shard 3 untouched by transfer");

        // Verify slot 3 bytes in output match small-e0.moex while slot 2 is untouched
        const auto outQwen = loadModel(QDir(qwenTransferOut).filePath("model.safetensors.index.json"));
        const auto archM = loadModel(archivePath);
        const auto archRaw = readBytes(archivePath);
        const auto outS1Raw = readBytes(QDir(qwenTransferOut).filePath(f1));
        const auto outS2Raw = readBytes(QDir(qwenTransferOut).filePath(f2));
        U64 guOff = 0, dnOff = 0;
        for (const auto& t : outQwen.tensors) {
            if (t.name == "model.layers.0.mlp.experts.gate_up_proj") guOff = t.offset;
            if (t.name == "model.layers.0.mlp.experts.down_proj") dnOff = t.offset;
        }
        for (const auto& at : archM.tensors) {
            QByteArray expected = archRaw.mid(int(at.offset), int(at.bytes));
            if (at.name == "gate.weight")
                assertTest(outS1Raw.mid(int(guOff) + 3 * 2 * stride, stride) == expected, "Qwen fused slot 3 gate matches archive");
            if (at.name == "up.weight")
                assertTest(outS1Raw.mid(int(guOff) + 3 * 2 * stride + stride, stride) == expected, "Qwen fused slot 3 up matches archive");
            if (at.name == "down.weight")
                assertTest(outS2Raw.mid(int(dnOff) + 3 * stride, stride) == expected, "Qwen fused slot 3 down matches archive");
        }
        assertTest(outS1Raw.mid(int(guOff) + 2 * 2 * stride, 2 * stride) == fusedGateUp.mid(2 * 2 * stride, 2 * stride),
                   "Qwen fused neighboring slot 2 untouched");

        // Reindex slots 0 <-> 4 across all 3 shards
        const auto rPlan = reindexSlots(qwenDir, qb, 0, 4);
        assertTest(rPlan.sharded && rPlan.edits.size() == 8, "Qwen fused cross-shard reindex planned (8 edits)");
        const QString qwenReindexOut = root.filePath("qwen-fused-reindex-out");
        const auto rStaged = reindexSlots(qwenDir, qb, 0, 4, qwenReindexOut, rPlan.review);
        assertTest(rStaged.sharded && rStaged.shardReceipts.size() == 3, "Qwen fused cross-shard reindex staged");

        // Verify slot 0 in reindex output now holds original slot 4 gate/up/down
        const auto rS1Raw = readBytes(QDir(qwenReindexOut).filePath(f1));
        const auto rS2Raw = readBytes(QDir(qwenReindexOut).filePath(f2));
        assertTest(rS1Raw.mid(int(guOff) + 0 * 2 * stride, 2 * stride) == fusedGateUp.mid(4 * 2 * stride, 2 * stride),
                   "Qwen fused reindex moved slot 4 gate_up into slot 0");
        assertTest(rS2Raw.mid(int(dnOff) + 0 * stride, stride) == repackedRaw.mid(int(downT.offset) + 4 * stride, stride),
                   "Qwen fused reindex moved slot 4 down into slot 0");

        // Granite block_sparse_moe.experts.gate_up_proj + down_proj across 2 shards
        const QString granDir = root.filePath("granite-fused-2shard");
        assertTest(QDir().mkpath(granDir), "mkpath granite-fused-2shard");
        const QString g1 = "model-00001-of-00002.safetensors", g2 = "model-00002-of-00002.safetensors";
        QJsonObject gh1{{"model.layers.0.block_sparse_moe.experts.gate_up_proj.weight", QJsonObject{
            {"dtype", "F32"}, {"shape", QJsonArray{6, 16, 6}}, {"data_offsets", QJsonArray{0, fusedGateUp.size()}}}}};
        QByteArray g2Payload = repackedRaw.mid(int(downT.offset), int(downT.bytes)) + repackedRaw.mid(int(routerT.offset), int(routerT.bytes));
        QJsonObject gh2{
            {"model.layers.0.block_sparse_moe.experts.down_proj.weight", QJsonObject{
                {"dtype", "F32"}, {"shape", QJsonArray{6, 6, 8}}, {"data_offsets", QJsonArray{0, int(downT.bytes)}}}},
            {"model.layers.0.block_sparse_moe.router.layer.weight", QJsonObject{
                {"dtype", "F32"}, {"shape", QJsonArray{6, 6}}, {"data_offsets", QJsonArray{int(downT.bytes), g2Payload.size()}}}}
        };
        writeSafetensorsFile(QDir(granDir).filePath(g1), gh1, fusedGateUp);
        writeSafetensorsFile(QDir(granDir).filePath(g2), gh2, g2Payload);
        const QString granIdx = writeShardIndex(granDir, QJsonObject{
            {"model.layers.0.block_sparse_moe.experts.gate_up_proj.weight", g1},
            {"model.layers.0.block_sparse_moe.experts.down_proj.weight", g2},
            {"model.layers.0.block_sparse_moe.router.layer.weight", g2}
        }, totalBytes);
        Binding gb = qb;
        gb.sha = hashFile(granIdx);
        gb.source["sha256"] = gb.sha;
        const auto grPlan = reindexSlots(granDir, gb, 1, 5);
        assertTest(grPlan.sharded && grPlan.edits.size() == 8, "Granite 3D fused cross-shard reindex planned");
        const QString granOut = root.filePath("granite-fused-2shard-out");
        const auto grStaged = reindexSlots(granDir, gb, 1, 5, granOut, grPlan.review);
        assertTest(grStaged.sharded && grStaged.shardReceipts.size() == 2, "Granite 3D fused cross-shard reindex staged");
    }

    // =========================================================================
    // Test 3: Scale-Aware Quantized Staging (F32 -> NVFP4 & F32 -> MXFP4)
    //         and Cross-Architecture Translated Expert Transfer (no witness)
    // =========================================================================
    {
        const int H = 32, I = 32, E = 2;
        // Build an F32 donor single-file checkpoint and export slot 0 as MOEX v2
        const QString donorPath = root.filePath("donor-f32-32.safetensors");
        QJsonObject dh; QByteArray dp;
        auto addD = [&](const QString& name, const QString& dtype, QJsonArray shape, const QByteArray& bytes) {
            const int off = dp.size();
            dp += bytes;
            dh[name] = QJsonObject{{"dtype", dtype}, {"shape", shape}, {"data_offsets", QJsonArray{off, dp.size()}}};
        };
        addD("model.layers.0.mlp.gate.weight", "F32", {E, H}, makeF32Pattern(E * H, 0.05f, 0.01f));
        for (int e = 0; e < E; ++e) {
            const QString ep = "model.layers.0.mlp.experts." + QString::number(e) + ".";
            addD(ep + "gate_proj.weight", "F32", {I, H}, makeF32Pattern(I * H, 0.1f + 0.05f * e, 0.03f));
            addD(ep + "up_proj.weight", "F32", {I, H}, makeF32Pattern(I * H, -0.08f + 0.04f * e, 0.025f));
            addD(ep + "down_proj.weight", "F32", {H, I}, makeF32Pattern(H * I, 0.12f - 0.03f * e, 0.02f));
        }
        writeSafetensorsFile(donorPath, dh, dp);

        Binding donorBind = readBinding(fd.filePath("small.binding.json"));
        donorBind.sha = hashFile(donorPath);
        donorBind.layer = 0; donorBind.count = E; donorBind.hidden = H; donorBind.intermediate = I;
        donorBind.precision = "F32"; donorBind.layout = "split";
        donorBind.source["sha256"] = donorBind.sha;
        donorBind.source["profile"] = "translated-swiglu-v1";
        donorBind.source["checkpoint"] = "weightlab/donor-translated-f32";
        donorBind.source["basisSha256"] = QString(64, 'a');
        donorBind.source["expertIds"] = QJsonArray{0, 1};
        donorBind.source["hidden"] = H;
        donorBind.source["intermediate"] = I;
        donorBind.source["precision"] = "F32";
        donorBind.source["layout"] = "split";
        const QString donorMoex = root.filePath("translated-donor-e0.moex");
        exportExpertMoex(loadModel(donorPath), donorBind, 0, donorMoex);

        // 3a) NVFP4 sharded target (2 shards, native U8 weights + F8_E4M3 weight_scale + F32 weight_scale_2 + F32 input_scale)
        const QString nvDir = root.filePath("nvfp4-sharded");
        assertTest(QDir().mkpath(nvDir), "mkpath nvfp4-sharded");
        const QString nv1 = "model-00001-of-00002.safetensors", nv2 = "model-00002-of-00002.safetensors";
        QJsonObject nvh[2], nvMap; QByteArray nvp[2];
        auto addNv = [&](int s, const QString& name, const QString& dtype, QJsonArray shape, const QByteArray& bytes) {
            const int off = nvp[s].size();
            nvp[s] += bytes;
            nvh[s][name] = QJsonObject{{"dtype", dtype}, {"shape", shape}, {"data_offsets", QJsonArray{off, nvp[s].size()}}};
            nvMap[name] = (s == 0 ? nv1 : nv2);
        };
        QByteArray oneF32(4, '\0');
        { float one = 1.0f; quint32 bits = 0; std::memcpy(&bits, &one, 4); qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(oneF32.data())); }
        addNv(0, "model.layers.0.mlp.gate.weight", "BF16", {E, H}, makeBf16Zero(E * H));
        for (int e = 0; e < E; ++e) {
            const int s = (e == 0 ? 0 : 1);
            const QString ep = "model.layers.0.mlp.experts." + QString::number(e) + ".";
            for (const QString& proj : QStringList{"gate_proj", "up_proj", "down_proj"}) {
                addNv(s, ep + proj + ".weight", "U8", {I, H / 2}, QByteArray(I * (H / 2), char(0x11 + e)));
                addNv(s, ep + proj + ".weight_scale", "F8_E4M3", {I, H / 16}, QByteArray(I * (H / 16), char(0x38))); // 1.0 in F8_E4M3
                addNv(s, ep + proj + ".weight_scale_2", "F32", {1}, oneF32);
                addNv(s, ep + proj + ".input_scale", "F32", {1}, oneF32);
            }
        }
        writeSafetensorsFile(QDir(nvDir).filePath(nv1), nvh[0], nvp[0]);
        writeSafetensorsFile(QDir(nvDir).filePath(nv2), nvh[1], nvp[1]);
        const QString nvIdx = writeShardIndex(nvDir, nvMap, U64(nvp[0].size() + nvp[1].size()));

        Binding nvBind = readBinding(fd.filePath("small.binding.json"));
        nvBind.sha = hashFile(nvIdx);
        nvBind.layer = 0; nvBind.count = E; nvBind.hidden = H; nvBind.intermediate = I;
        nvBind.precision = "NVFP4"; nvBind.layout = "split";
        nvBind.source["sha256"] = nvBind.sha;
        nvBind.source["profile"] = "swiglu-v1";
        nvBind.source["checkpoint"] = "weightlab/target-nvfp4-sharded";
        nvBind.source["basisSha256"] = QString(64, 'b');
        nvBind.source["expertIds"] = QJsonArray{0, 1};
        nvBind.source["hidden"] = H;
        nvBind.source["intermediate"] = I;
        nvBind.source["precision"] = "NVFP4";
        nvBind.source["layout"] = "split";

        // Notice: donorMoex has profile "translated-swiglu-v1" and NO witness slot in nvDir!
        const auto nvPlan = transferExpert(donorMoex, nvDir, nvBind, 1);
        assertTest(nvPlan.allowed && nvPlan.sharded && nvPlan.targetPrecision == "NVFP4", "F32 translated -> NVFP4 sharded plan allowed");
        assertTest(nvPlan.ranges.size() == 12, "NVFP4 target plans all 12 weight+scale sidecar ranges");
        // Verify cross-arch sharded preview describes exact verification scope accurately
        assertTest(nvPlan.reason.contains("target index SHA-256 verified against binding")
                   && nvPlan.reason.contains("planned target tensor byte ranges")
                   && !nvPlan.reason.contains("target shards verified by SHA-256"),
                   "cross-arch sharded preview accurately scopes SHA-256 verification to index + planned ranges");
        assertTest(nvPlan.json()["targetVerification"].toString() == "index-sha256-and-planned-ranges",
                   "sharded transfer plan JSON exposes targetVerification scope");
        // Single-file cross-arch preview hashes the full target checkpoint against binding.sha
        const auto singleCrossPlan = transferExpert(donorMoex, donorPath, donorBind, 1);
        assertTest(singleCrossPlan.allowed && !singleCrossPlan.sharded
                   && singleCrossPlan.reason.contains("target checkpoint verified by SHA-256")
                   && !singleCrossPlan.json().contains("targetVerification"),
                   "cross-arch single-file preview verifies full target checkpoint SHA-256");

        const QString nvOut = root.filePath("nvfp4-sharded-out");
        const auto nvStaged = transferExpert(donorMoex, nvDir, nvBind, 1, nvOut, nvPlan.manifest);
        assertTest(nvStaged.allowed && nvStaged.shardReceipts.size() == 2, "NVFP4 sharded CoW transfer succeeded");
        assertTest(hashFile(QDir(nvDir).filePath(nv1)) == hashFile(QDir(nvOut).filePath(nv1)), "NVFP4 untouched shard 0 identical");
        {
            const QJsonObject nvJson = nvStaged.json();
            assertTest(nvJson["untouchedShardPolicy"].toString() == "hard-link-or-copy", "default policy is hard-link-or-copy");
            const QJsonObject r0 = nvStaged.shardReceipts[0].toObject();
            const QJsonObject r1 = nvStaged.shardReceipts[1].toObject();
            assertTest(r1["modified"].toBool() && r1["storage"].toString() == "copied-and-patched" && !r1["hardLinked"].toBool(),
                       "modified shard receipt reports copied-and-patched");
#ifndef Q_OS_WIN
            assertTest(!r0["modified"].toBool() && r0["storage"].toString() == "hard-link" && r0["hardLinked"].toBool()
                       && r0["warning"].toString().contains("in-place modification"),
                       "hard-linked untouched shard receipt surfaces in-place mutation warning");
            assertTest(nvJson["hardLinkNotice"].toString().contains("external in-place edits"),
                       "top-level transfer receipt surfaces hardLinkNotice when untouched shards are hard-linked");
#endif
        }
        // Verify target remained native U8 + F8_E4M3 (NOT promoted to float)
        const auto nvOutModel = loadModel(QDir(nvOut).filePath("model.safetensors.index.json"));
        for (const auto& t : nvOutModel.tensors) {
            if (t.name.endsWith(".weight") && t.name.contains(".experts."))
                assertTest(t.dtype == "U8", "NVFP4 weight stayed native U8 (no float promotion)");
            if (t.name.endsWith(".weight_scale"))
                assertTest(t.dtype == "F8_E4M3", "NVFP4 weight_scale stayed F8_E4M3");
        }

        // 3b) MXFP4 sharded target (native U8 weights + U8 E8M0 weight_scale)
        const QString mxDir = root.filePath("mxfp4-sharded");
        assertTest(QDir().mkpath(mxDir), "mkpath mxfp4-sharded");
        const QString mx1 = "model-00001-of-00002.safetensors", mx2 = "model-00002-of-00002.safetensors";
        QJsonObject mxh[2], mxMap; QByteArray mxp[2];
        auto addMx = [&](int s, const QString& name, const QString& dtype, QJsonArray shape, const QByteArray& bytes) {
            const int off = mxp[s].size();
            mxp[s] += bytes;
            mxh[s][name] = QJsonObject{{"dtype", dtype}, {"shape", shape}, {"data_offsets", QJsonArray{off, mxp[s].size()}}};
            mxMap[name] = (s == 0 ? mx1 : mx2);
        };
        addMx(0, "model.layers.0.mlp.gate.weight", "BF16", {E, H}, makeBf16Zero(E * H));
        for (int e = 0; e < E; ++e) {
            const int s = (e == 0 ? 0 : 1);
            const QString ep = "model.layers.0.mlp.experts." + QString::number(e) + ".";
            for (const QString& proj : QStringList{"gate_proj", "up_proj", "down_proj"}) {
                addMx(s, ep + proj + ".weight", "U8", {I, H / 2}, QByteArray(I * (H / 2), char(0x22 + e)));
                addMx(s, ep + proj + ".weight_scale", "U8", {I, H / 32}, QByteArray(I * (H / 32), char(127))); // 2^0 = 1.0 in E8M0
            }
        }
        writeSafetensorsFile(QDir(mxDir).filePath(mx1), mxh[0], mxp[0]);
        writeSafetensorsFile(QDir(mxDir).filePath(mx2), mxh[1], mxp[1]);
        const QString mxIdx = writeShardIndex(mxDir, mxMap, U64(mxp[0].size() + mxp[1].size()));

        Binding mxBind = nvBind;
        mxBind.sha = hashFile(mxIdx);
        mxBind.precision = "MXFP4";
        mxBind.source["sha256"] = mxBind.sha;
        mxBind.source["precision"] = "MXFP4";

        const auto mxPlan = transferExpert(donorMoex, mxDir, mxBind, 1);
        assertTest(mxPlan.allowed && mxPlan.sharded && mxPlan.targetPrecision == "MXFP4", "F32 translated -> MXFP4 sharded plan allowed");
        assertTest(mxPlan.ranges.size() == 6, "MXFP4 target plans all 6 weight+E8M0 scale ranges");
        const QString mxOut = root.filePath("mxfp4-sharded-out");
        const auto mxStaged = transferExpert(donorMoex, mxDir, mxBind, 1, mxOut, mxPlan.manifest);
        assertTest(mxStaged.allowed && mxStaged.shardReceipts.size() == 2, "MXFP4 sharded CoW transfer succeeded");

        // Verify E8M0 scales written are finite (no 255 NaN bytes) and dtype remained U8
        const auto mxOutModel = loadModel(QDir(mxOut).filePath("model.safetensors.index.json"));
        const auto mxOutS2 = readBytes(QDir(mxOut).filePath(mx2));
        for (const auto& t : mxOutModel.tensors) {
            if (t.name.endsWith(".weight_scale") && t.name.contains(".experts.1.")) {
                assertTest(t.dtype == "U8", "MXFP4 scale stayed U8 E8M0");
                QByteArray sc = mxOutS2.mid(int(t.offset), int(t.bytes));
                for (char c : sc) assertTest(quint8(c) != 255, "MXFP4 E8M0 scale is finite (!= 255)");
            }
        }

        // Tampered translated archive must still fail SHA-256 verification
        QByteArray badArch = readBytes(donorMoex);
        badArch[badArch.size() - 1] = char(badArch.back() ^ 0x01);
        const QString badArchPath = root.filePath("tampered-translated.moex");
        putNew(badArchPath, badArch);
        bool tamperRefused = false;
        try {
            transferExpert(badArchPath, mxDir, mxBind, 1);
        } catch (const Error&) {
            tamperRefused = true;
        }
        assertTest(tamperRefused, "tampered translated archive rejected by strict SHA-256");

        // Security guardrail: symlinked shard in source directory rejected
#ifndef Q_OS_WIN
        const QString symDir = root.filePath("symlink-shard-bad");
        assertTest(QDir().mkpath(symDir), "mkpath symlink-shard-bad");
        assertTest(::symlink(QDir(mxDir).filePath(mx1).toLocal8Bit().constData(),
                             QDir(symDir).filePath(mx1).toLocal8Bit().constData()) == 0, "create test symlink");
        putNew(QDir(symDir).filePath(mx2), readBytes(QDir(mxDir).filePath(mx2)));
        writeShardIndex(symDir, mxMap, U64(mxp[0].size() + mxp[1].size()));
        bool symRefused = false;
        try {
            loadModel(QDir(symDir).filePath("model.safetensors.index.json"));
        } catch (const Error&) {
            symRefused = true;
        }
        assertTest(symRefused, "symlinked shard rejected");
#endif

        // =====================================================================
        // Test 4: Hard-Linked Shard Source Isolation Across Chained CoW Writes
        // =====================================================================
        // Step 1 staged nvOut from nvDir, modifying shard 2 (nv2) while hard-linking
        // untouched shard 1 (nv1 -> expert 0 + router). Now stage a SECOND CoW write
        // using nvOut as the source and targeting slot 0 (which lives in the hard-linked
        // shard nv1). Verify that writing to the hard-linked shard allocates a new file
        // and NEVER mutates nvDir/nv1 or nvOut/nv1 through the hard link.
        {
            const QString origNv1Sha = hashFile(QDir(nvDir).filePath(nv1));
            const QString origNv2Sha = hashFile(QDir(nvDir).filePath(nv2));
            const QString step1Nv1Sha = hashFile(QDir(nvOut).filePath(nv1));
            const QString step1Nv2Sha = hashFile(QDir(nvOut).filePath(nv2));
            assertTest(origNv1Sha == step1Nv1Sha, "step 1 untouched shard 1 matches source");
#ifndef Q_OS_WIN
            struct stat stOrig1{}, stStep1_1{};
            assertTest(::stat(QDir(nvDir).filePath(nv1).toLocal8Bit().constData(), &stOrig1) == 0 &&
                       ::stat(QDir(nvOut).filePath(nv1).toLocal8Bit().constData(), &stStep1_1) == 0,
                       "stat hard-linked shard 1");
            assertTest(stOrig1.st_ino == stStep1_1.st_ino && stOrig1.st_dev == stStep1_1.st_dev,
                       "step 1 untouched shard 1 is hard-linked to original source");
#endif
            Binding step2Bind = nvBind;
            step2Bind.sha = hashFile(QDir(nvOut).filePath("model.safetensors.index.json"));
            step2Bind.source["sha256"] = step2Bind.sha;

            const auto step2Plan = transferExpert(donorMoex, nvOut, step2Bind, 0);
            assertTest(step2Plan.allowed && step2Plan.sharded, "chained CoW plan on hard-linked shard allowed");
            const QString nvOut2 = root.filePath("nvfp4-sharded-out-step2");
            const auto step2Staged = transferExpert(donorMoex, nvOut, step2Bind, 0, nvOut2, step2Plan.manifest);
            assertTest(step2Staged.allowed && step2Staged.shardReceipts.size() == 2, "chained CoW write on hard-linked shard succeeded");

            // Original source shard 1 and step 1 shard 1 MUST be completely unmutated!
            assertTest(hashFile(QDir(nvDir).filePath(nv1)) == origNv1Sha, "original source shard 1 untouched after writing hard-linked copy");
            assertTest(hashFile(QDir(nvDir).filePath(nv2)) == origNv2Sha, "original source shard 2 untouched after chained CoW write");
            assertTest(hashFile(QDir(nvOut).filePath(nv1)) == step1Nv1Sha, "step 1 shard 1 untouched after chained CoW write");
            assertTest(hashFile(QDir(nvOut).filePath(nv2)) == step1Nv2Sha, "step 1 shard 2 untouched after chained CoW write");
            assertTest(hashFile(QDir(nvOut2).filePath(nv1)) != origNv1Sha, "step 2 modified shard 1 has new expert bytes");
            assertTest(hashFile(QDir(nvOut2).filePath(nv2)) == step1Nv2Sha, "step 2 untouched shard 2 preserved verbatim");
#ifndef Q_OS_WIN
            struct stat stStep2_1{}, stStep1_2{}, stStep2_2{};
            assertTest(::stat(QDir(nvOut2).filePath(nv1).toLocal8Bit().constData(), &stStep2_1) == 0, "stat step 2 modified shard 1");
            assertTest(stStep2_1.st_ino != stOrig1.st_ino && stStep2_1.st_ino != stStep1_1.st_ino,
                       "step 2 modified shard 1 broke hard link with a new inode");
            assertTest(::stat(QDir(nvOut).filePath(nv2).toLocal8Bit().constData(), &stStep1_2) == 0 &&
                       ::stat(QDir(nvOut2).filePath(nv2).toLocal8Bit().constData(), &stStep2_2) == 0,
                       "stat step 2 untouched shard 2");
            assertTest(stStep1_2.st_ino == stStep2_2.st_ino && stStep1_2.st_dev == stStep2_2.st_dev,
                       "step 2 untouched shard 2 hard-linked to step 1");
#endif
        }

        // =====================================================================
        // Test 5: Derived MOEX v3 Archive (canStage=false) Strictly Rejected
        // =====================================================================
        {
            // Construct a 2x-width F32 source (64x64) and 1x-width F32 receiver (32x32)
            // to export a real, verified MOEX v3 derived archive with canStage=false.
            const int H2 = 2 * H, I2 = 2 * I;
            const QString widePath = root.filePath("wide-f32-64.safetensors");
            QJsonObject wh; QByteArray wp;
            auto addW = [&](const QString& name, const QString& dtype, QJsonArray shape, const QByteArray& bytes) {
                const int off = wp.size();
                wp += bytes;
                wh[name] = QJsonObject{{"dtype", dtype}, {"shape", shape}, {"data_offsets", QJsonArray{off, wp.size()}}};
            };
            addW("model.layers.0.mlp.gate.weight", "F32", {E, H2}, makeF32Pattern(E * H2, 0.04f, 0.01f));
            for (int e = 0; e < E; ++e) {
                const QString ep = "model.layers.0.mlp.experts." + QString::number(e) + ".";
                addW(ep + "gate_proj.weight", "F32", {I2, H2}, makeF32Pattern(I2 * H2, 0.09f + 0.02f * e, 0.015f));
                addW(ep + "up_proj.weight", "F32", {I2, H2}, makeF32Pattern(I2 * H2, -0.07f + 0.02f * e, 0.012f));
                addW(ep + "down_proj.weight", "F32", {H2, I2}, makeF32Pattern(H2 * I2, 0.11f - 0.02f * e, 0.014f));
            }
            writeSafetensorsFile(widePath, wh, wp);

            Binding wideBind = donorBind;
            wideBind.sha = hashFile(widePath);
            wideBind.hidden = H2; wideBind.intermediate = I2;
            wideBind.source["sha256"] = wideBind.sha;
            wideBind.source["profile"] = "swiglu-v1";
            wideBind.source["checkpoint"] = "weightlab/wide-f32-64";
            wideBind.source["basisSha256"] = QString(64, 'c');
            wideBind.source["hidden"] = H2;
            wideBind.source["intermediate"] = I2;
            const QString wideMoex = root.filePath("wide-e0.moex");
            exportExpertMoex(loadModel(widePath), wideBind, 0, wideMoex);

            const QString derivedV3Path = root.filePath("derived-canstage-false-v3.moex");
            exportProjectedExpert(wideMoex, donorMoex, 0, derivedV3Path, hashFile(wideMoex), hashFile(donorMoex));
            const auto derivedM = loadModel(derivedV3Path);
            assertTest(derivedM.derivedOperator && derivedM.format == "MOEX v3"
                       && derivedM.archiveManifest["canStage"] == QJsonValue(false),
                       "loaded real derived MOEX v3 archive with canStage=false");

            auto expectDerivedRejected = [&](const std::function<void()>& fn, const QString& label) {
                bool rejected = false;
                try {
                    fn();
                } catch (const Error& e) {
                    rejected = QString::fromUtf8(e.what()).contains("canStage=false");
                }
                assertTest(rejected, label);
            };

            const QString forbiddenSingleOut = root.filePath("derived-should-not-stage.safetensors");
            const QString forbiddenShardedOut = root.filePath("derived-should-not-stage-dir");
            // Preview and staging must be rejected on both single-file and sharded targets,
            // even when allowCrossArch=true is explicitly passed.
            expectDerivedRejected([&]{ transferExpert(derivedV3Path, donorPath, donorBind, 1); },
                                  "derived v3 rejected on single-file preview (allowCrossArch=false)");
            expectDerivedRejected([&]{ transferExpert(derivedV3Path, donorPath, donorBind, 1, {}, {}, {}, true); },
                                  "derived v3 rejected on single-file preview (allowCrossArch=true)");
            expectDerivedRejected([&]{ transferExpert(derivedV3Path, donorPath, donorBind, 1, forbiddenSingleOut, derivedM.manifestHash, {}, true); },
                                  "derived v3 rejected on single-file staging (allowCrossArch=true)");
            expectDerivedRejected([&]{ transferExpert(derivedV3Path, nvDir, nvBind, 1); },
                                  "derived v3 rejected on sharded preview (allowCrossArch=false)");
            expectDerivedRejected([&]{ transferExpert(derivedV3Path, nvDir, nvBind, 1, {}, {}, {}, true); },
                                  "derived v3 rejected on sharded preview (allowCrossArch=true)");
            expectDerivedRejected([&]{ transferExpert(derivedV3Path, nvDir, nvBind, 1, forbiddenShardedOut, derivedM.manifestHash, {}, true); },
                                  "derived v3 rejected on sharded staging (allowCrossArch=true)");
            assertTest(!QFileInfo::exists(forbiddenSingleOut) && !QFileInfo::exists(forbiddenShardedOut),
                       "rejected derived v3 staging created no output files or directories");
        }

        // =====================================================================
        // Test 6: Independent Copy Mode (copyUntouchedShards=true) vs Hard-Link
        //         for transferExpert & reindexSlots (External In-Place Safety)
        // =====================================================================
        {
            const QString origNv1Sha = hashFile(QDir(nvDir).filePath(nv1));
            const QString nvIndepOut = root.filePath("nvfp4-sharded-independent-copy");
            const auto indepStaged = transferExpert(donorMoex, nvDir, nvBind, 1, nvIndepOut, nvPlan.manifest, {}, false, true);
            assertTest(indepStaged.allowed && indepStaged.sharded && indepStaged.copyUntouchedShards && indepStaged.shardReceipts.size() == 2,
                       "independent-copy sharded transfer succeeded");
            assertTest(hashFile(QDir(nvIndepOut).filePath(nv1)) == origNv1Sha, "independent-copy untouched shard matches source SHA-256");

            const QJsonObject indepJson = indepStaged.json();
            assertTest(indepJson["untouchedShardPolicy"].toString() == "independent-copy", "receipt records independent-copy policy");
            assertTest(!indepJson.contains("hardLinkNotice"), "independent-copy receipt omits hardLinkNotice");
            const QJsonObject ir0 = indepStaged.shardReceipts[0].toObject();
            assertTest(!ir0["modified"].toBool() && ir0["storage"].toString() == "independent-copy"
                       && !ir0["hardLinked"].toBool() && !ir0.contains("warning"),
                       "independent-copy untouched shard receipt has no hard-link warning");
#ifndef Q_OS_WIN
            struct stat stSrc{}, stIndep{};
            assertTest(::stat(QDir(nvDir).filePath(nv1).toLocal8Bit().constData(), &stSrc) == 0 &&
                       ::stat(QDir(nvIndepOut).filePath(nv1).toLocal8Bit().constData(), &stIndep) == 0,
                       "stat independent-copy untouched shard");
            assertTest(stSrc.st_ino != stIndep.st_ino, "independent-copy untouched shard has distinct inode (not hard-linked)");
#endif
            // Simulate an external program mutating the output untouched shard in place;
            // original source shard MUST remain completely untouched.
            {
                QFile extEdit(QDir(nvIndepOut).filePath(nv1));
                assertTest(extEdit.open(QIODevice::ReadWrite), "open independent-copy shard for external in-place mutation test");
                assertTest(extEdit.seek(extEdit.size() - 1), "seek to last byte of independent-copy shard");
                char b = 0;
                assertTest(extEdit.read(&b, 1) == 1, "read last byte");
                b = char(b ^ 0xFF);
                assertTest(extEdit.seek(extEdit.size() - 1) && extEdit.write(&b, 1) == 1 && extEdit.flush(),
                           "mutate last byte of independent-copy shard in place");
                extEdit.close();
            }
            assertTest(hashFile(QDir(nvDir).filePath(nv1)) == origNv1Sha,
                       "source shard untouched after external in-place mutation of independent-copy output shard");
            assertTest(hashFile(QDir(nvIndepOut).filePath(nv1)) != origNv1Sha,
                       "independent-copy output shard reflects external mutation independently");

            // Also verify reindexSlots(..., routerOnly=true, copyUntouchedShards=true) produces independent copies
            // (shard 1 holds router -> modified; shard 2 holds expert 1 -> untouched)
            const auto rOnlyPlan = reindexSlots(nvDir, nvBind, 0, 1, {}, {}, {}, true);
            assertTest(rOnlyPlan.sharded && rOnlyPlan.routerOnly, "sharded router-only reindex planned");
            const QString rLinkOut = root.filePath("nvfp4-reindex-hardlink");
            const auto rLinkStaged = reindexSlots(nvDir, nvBind, 0, 1, rLinkOut, rOnlyPlan.review, {}, true, false);
            assertTest(rLinkStaged.shardReceipts.size() == 2, "sharded router-only reindex (default hard-link) staged");
#ifndef Q_OS_WIN
            assertTest(rLinkStaged.shardReceipts[1].toObject()["hardLinked"].toBool()
                       && rLinkStaged.json().contains("hardLinkNotice"),
                       "sharded reindex default mode surfaces hardLinkNotice for untouched shard");
#endif
            const QString rIndepOut = root.filePath("nvfp4-reindex-independent");
            const auto rIndepStaged = reindexSlots(nvDir, nvBind, 0, 1, rIndepOut, rOnlyPlan.review, {}, true, true);
            assertTest(rIndepStaged.shardReceipts.size() == 2 && rIndepStaged.copyUntouchedShards,
                       "sharded router-only reindex (independent copy) staged");
            assertTest(rIndepStaged.shardReceipts[1].toObject()["storage"].toString() == "independent-copy"
                       && !rIndepStaged.shardReceipts[1].toObject()["hardLinked"].toBool()
                       && !rIndepStaged.json().contains("hardLinkNotice"),
                       "sharded reindex independent-copy mode has no hard links and omits hardLinkNotice");
#ifndef Q_OS_WIN
            struct stat stSrc2{}, stRIndep2{};
            assertTest(::stat(QDir(nvDir).filePath(nv2).toLocal8Bit().constData(), &stSrc2) == 0 &&
                       ::stat(QDir(rIndepOut).filePath(nv2).toLocal8Bit().constData(), &stRIndep2) == 0,
                       "stat reindex independent-copy untouched shard");
            assertTest(stSrc2.st_ino != stRIndep2.st_ino, "reindex independent-copy untouched shard has distinct inode");
#endif
        }

        // =====================================================================
        // Test 7: Copied Untouched Shard Header-Hash Mismatch Detection &
        //         Staging Cleanup (TOCTOU Defense)
        // =====================================================================
        {
            auto copyDirFiles = [](const QString& fromDir, const QString& toDir) {
                assertTest(QDir().mkpath(toDir), "mkpath tamper fixture dir: " + toDir);
                for (const auto& fi : QDir(fromDir).entryInfoList(QDir::Files | QDir::NoDotAndDotDot)) {
                    putNew(QDir(toDir).filePath(fi.fileName()), readBytes(fi.absoluteFilePath()));
                }
            };
            auto countStageDirs = [](const QString& parentDir) {
                return QDir(parentDir).entryList(QStringList{".weightlab-sharded-*"}, QDir::Dirs | QDir::Hidden | QDir::NoDotAndDotDot).size();
            };

            // 7a: Tamper untouched shard header between readShardedModel and copy
            const QString tamperDirA = root.filePath("nvfp4-tamper-precopy");
            copyDirFiles(nvDir, tamperDirA);
            const QString tamperOutA = root.filePath("nvfp4-tamper-precopy-out");
            const int stagesBeforeA = countStageDirs(root.absolutePath());
            bool mutatedA = false;
            bool caughtA = false;
            try {
                (void)transferExpert(donorMoex, tamperDirA, nvBind, 1, tamperOutA, nvPlan.manifest,
                    [&](const QString& stage, U64, U64) {
                        if (!mutatedA && stage.startsWith("Reading planned target range")) {
                            mutatedA = true;
                            QFile f(QDir(tamperDirA).filePath(nv1));
                            if (f.open(QIODevice::ReadWrite)) {
                                // Flip a byte inside the SafeTensors JSON header (bytes 8..headerEnd) preserving file size
                                f.seek(10);
                                char ch = 0;
                                if (f.read(&ch, 1) == 1) {
                                    ch = (ch == ' ') ? 'X' : ' ';
                                    f.seek(10);
                                    f.write(&ch, 1);
                                    f.flush();
                                }
                                f.close();
                            }
                        }
                        return true;
                    }, false, true);
            } catch (const std::exception& e) {
                const QString msg = QString::fromUtf8(e.what());
                assertTest(msg.contains("header", Qt::CaseInsensitive), "pre-copy tamper error mentions header: " + msg);
                caughtA = true;
            }
            assertTest(mutatedA && caughtA, "header-hash mismatch detected before copying untouched shard");
            assertTest(!QFileInfo::exists(tamperOutA), "failed pre-copy tamper created no output directory");
            assertTest(countStageDirs(root.absolutePath()) == stagesBeforeA, "failed pre-copy tamper cleaned up staging directory");

            // 7b: Tamper untouched shard header mid-copy (after initial header check passed)
            const QString tamperDirB = root.filePath("nvfp4-tamper-midcopy");
            copyDirFiles(nvDir, tamperDirB);
            const QString tamperOutB = root.filePath("nvfp4-tamper-midcopy-out");
            const int stagesBeforeB = countStageDirs(root.absolutePath());
            bool mutatedB = false;
            bool caughtB = false;
            try {
                (void)transferExpert(donorMoex, tamperDirB, nvBind, 1, tamperOutB, nvPlan.manifest,
                    [&](const QString& stage, U64, U64) {
                        if (!mutatedB && stage.startsWith("Copying untouched shard")) {
                            mutatedB = true;
                            QFile f(QDir(tamperDirB).filePath(nv1));
                            if (f.open(QIODevice::ReadWrite)) {
                                f.seek(10);
                                char ch = 0;
                                if (f.read(&ch, 1) == 1) {
                                    ch = (ch == ' ') ? 'Y' : ' ';
                                    f.seek(10);
                                    f.write(&ch, 1);
                                    f.flush();
                                }
                                f.close();
                            }
                        }
                        return true;
                    }, false, true);
            } catch (const std::exception& e) {
                const QString msg = QString::fromUtf8(e.what());
                assertTest(msg.contains("header", Qt::CaseInsensitive) || msg.contains("SHA-256", Qt::CaseInsensitive),
                           "mid-copy tamper error mentions header/SHA-256: " + msg);
                caughtB = true;
            }
            assertTest(mutatedB && caughtB, "header-hash mismatch detected during/after copying untouched shard");
            assertTest(!QFileInfo::exists(tamperOutB), "failed mid-copy tamper created no output directory");
            assertTest(countStageDirs(root.absolutePath()) == stagesBeforeB, "failed mid-copy tamper cleaned up staging directory");
        }

        // =====================================================================
        // Test 8: CLI --copy-untouched-shards & --allow-cross-arch Wiring +
        //         TransferReview Sharded Checkbox Verification
        // =====================================================================
        {
            const QString nvBindPath = root.filePath("nvfp4-cli.binding.json");
            putNew(nvBindPath, QJsonDocument(nvBind.source).toJson(QJsonDocument::Indented));
            const QString exe = QCoreApplication::applicationFilePath();
            auto runCli = [&](const QStringList& cliArgs) {
                QProcess proc;
                QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
                env.insert("QT_QPA_PLATFORM", "offscreen");
                proc.setProcessEnvironment(env);
                proc.start(exe, cliArgs);
                assertTest(proc.waitForStarted(10000) && proc.waitForFinished(30000),
                           "CLI process finished: " + cliArgs.join(" "));
                return std::tuple<int, QByteArray, QByteArray>{
                    proc.exitCode(), proc.readAllStandardOutput(), proc.readAllStandardError()};
            };

            // 8a: --plan-transfer with --copy-untouched-shards and --allow-cross-arch
            auto [rcPlan, outPlan, errPlan] = runCli({
                "--plan-transfer", donorMoex, nvDir, nvBindPath, "1",
                "--allow-cross-arch", "--copy-untouched-shards"});
            assertTest(rcPlan == 0, "CLI --plan-transfer exited 0: " + QString::fromUtf8(errPlan));
            const QJsonObject cliPlanJson = QJsonDocument::fromJson(outPlan).object();
            assertTest(cliPlanJson["allowed"].toBool() && cliPlanJson["sharded"].toBool(),
                       "CLI --plan-transfer returned allowed sharded plan");
            const QString cliManifestSha = cliPlanJson["archiveManifestSHA256"].toString();
            assertTest(cliManifestSha == nvPlan.manifest, "CLI plan manifest matches API plan");

            // 8b: --apply-transfer with --copy-untouched-shards produces independent copies (no hardLinkNotice)
            const QString cliTransferOut = root.filePath("nvfp4-cli-transfer-indep");
            auto [rcApply, outApply, errApply] = runCli({
                "--apply-transfer", donorMoex, nvDir, nvBindPath, "1",
                cliManifestSha, cliTransferOut, "--allow-cross-arch", "--copy-untouched-shards"});
            assertTest(rcApply == 0, "CLI --apply-transfer --copy-untouched-shards exited 0: " + QString::fromUtf8(errApply));
            const QJsonObject cliApplyJson = QJsonDocument::fromJson(outApply).object();
            assertTest(cliApplyJson["untouchedShardPolicy"].toString() == "independent-copy",
                       "CLI --apply-transfer --copy-untouched-shards records independent-copy policy");
            assertTest(!cliApplyJson.contains("hardLinkNotice"),
                       "CLI --apply-transfer --copy-untouched-shards omits hardLinkNotice");
            const QJsonArray cliShards = cliApplyJson["shards"].toArray();
            assertTest(cliShards.size() == 2 && cliShards[0].toObject()["storage"].toString() == "independent-copy"
                       && !cliShards[0].toObject()["hardLinked"].toBool(),
                       "CLI --apply-transfer untouched shard is independent-copy");
#ifndef Q_OS_WIN
            struct stat stCliSrc{}, stCliDst{};
            assertTest(::stat(QDir(nvDir).filePath(nv1).toLocal8Bit().constData(), &stCliSrc) == 0 &&
                       ::stat(QDir(cliTransferOut).filePath(nv1).toLocal8Bit().constData(), &stCliDst) == 0,
                       "stat CLI independent-copy untouched shard");
            assertTest(stCliSrc.st_ino != stCliDst.st_ino, "CLI --copy-untouched-shards created distinct inode");
#endif

            // 8c: --apply-router-redirect with --copy-untouched-shards
            const auto cliRPlan = reindexSlots(nvDir, nvBind, 0, 1, {}, {}, {}, true);
            const QString cliReindexOut = root.filePath("nvfp4-cli-redirect-indep");
            auto [rcRedir, outRedir, errRedir] = runCli({
                "--apply-router-redirect", nvDir, nvBindPath, "0", "1",
                cliRPlan.review, cliReindexOut, "--copy-untouched-shards"});
            assertTest(rcRedir == 0, "CLI --apply-router-redirect --copy-untouched-shards exited 0: " + QString::fromUtf8(errRedir));
            const QJsonObject cliRedirJson = QJsonDocument::fromJson(outRedir).object();
            assertTest(cliRedirJson["untouchedShardPolicy"].toString() == "independent-copy"
                       && !cliRedirJson.contains("hardLinkNotice"),
                       "CLI --apply-router-redirect --copy-untouched-shards produces independent copies");

            // 8d: TransferReview dialog exposes copyUntouchedShards checkbox for sharded plans
            TransferPlan shardedCopyPlan = nvPlan;
            shardedCopyPlan.copyUntouchedShards = true;
            TransferReview shardedReview(shardedCopyPlan, "donor.moex", "nvfp4-sharded");
            assertTest(shardedReview.copyUntouchedShards(), "TransferReview reflects copyUntouchedShards=true for sharded plan");
        }
    }
}

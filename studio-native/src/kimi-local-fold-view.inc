void showKimiLocalFoldReceipt(const QJsonObject& r, QWidget* parent) {
    QDialog d(parent);
    d.setWindowTitle("Kimi finite-domain local SwiGLU folding receipt");
    d.setAccessibleName("Kimi finite-domain local SwiGLU folding receipt");
    auto* root = new QVBoxLayout(&d);
    root->setContentsMargins(10, 6, 10, 6);
    root->setSpacing(5);

    const bool canStage = r["canStage"].toBool();
    const auto staged = r["staging"].toObject()["staged"].toBool();
    const QString badgeText = staged
        ? "Verified & staged into native SafeTensors · zero custom runtime operators"
        : (canStage ? "Fidelity gates passed · ready for native SafeTensors staging"
                    : "Staging blocked · one or more fidelity gates failed");
    auto* badge = qwenWrapped(badgeText, "neutralBadge");
    badge->setAccessibleName("Local SwiGLU folding gate status");
    root->addWidget(badge);

    auto* v = qwenBody(root);
    const auto target = r["target"].toObject();
    const auto metrics = r["heldOutMetrics"].toObject();
    const auto domain = r["domainEnvelope"].toObject();
    const auto norm = r["normCalibration"].toObject();
    const auto nonAdd = norm["nonAdditivityErrorBounds"].toObject();
    const auto rounding = r["bf16Rounding"].toObject();
    const auto gates = r["fidelityGates"].toObject();

    v->addWidget(qwenWrapped(
        QString("Target: L%1 / E%2 · %3 · %4 · H=%5, F=%6 · map %7")
            .arg(target["layer"].toInt())
            .arg(target["slot"].toInt())
            .arg(target["layoutKind"].toString("unknown"), target["dtype"].toString("unknown"))
            .arg(target["hidden"].toInt())
            .arg(target["intermediate"].toInt())
            .arg(target["coordinateMap"].toString()),
        "heading"));

    auto* table = new QTableWidget(10, 2);
    table->setAccessibleName("Local SwiGLU fidelity metrics");
    table->setHorizontalHeaderLabels({"Metric", "Measured value"});
    table->verticalHeader()->hide();
    table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    table->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
    table->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    table->setTextElideMode(Qt::ElideNone);
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->setMinimumHeight(255);
    const auto dataset = r["dataset"].toObject();
    const QVector<QPair<QString, QString>> rows{
        {"Held-out relative L2", QString("%1 (BF16 vs full Kimi · threshold ≤ %2)").arg(metrics["relativeL2Error"].toDouble(), 0, 'g', 6).arg(gates["maxRelativeL2Threshold"].toDouble(), 0, 'g', 4)},
        {"Held-out cosine", QString("%1 (mean %2)").arg(metrics["cosineSimilarity"].toDouble(), 0, 'g', 8).arg(metrics["meanCosineSimilarity"].toDouble(), 0, 'g', 8)},
        {"BF16 rounding error", QString("output relL2 %1 · weight maxAbs %2").arg(rounding["outputRelativeL2"].toDouble(), 0, 'g', 5).arg(rounding["maxAbsWeightError"].toDouble(), 0, 'g', 5)},
        {"Activation radius", QString("cal %1 · held-out max %2 · OOD %3").arg(domain["calibrationRadius"].toDouble(), 0, 'g', 5).arg(domain["heldOutMaxNorm"].toDouble(), 0, 'g', 5).arg(domain["outOfDomainCount"].toInt())},
        {"Empirical inv-RMS", QString("%1 · single-slot norm relL2 %2").arg(norm["empiricalInverseRMS"].toDouble(), 0, 'g', 6).arg(norm["singleSlotNormRelativeL2"].toDouble(), 0, 'g', 5)},
        {"Non-additivity bound", QString("worst-case rel %1 (rho=1: %2)").arg(nonAdd["worstCaseNonAdditivityRelativeBound"].toDouble(), 0, 'g', 5).arg(nonAdd["coActivationEqualEnergyRelativeBound"].toDouble(), 0, 'g', 4)},
        {"Activation source", QString("%1 · targetLayer=%2 · independentHeldOut=%3").arg(dataset["captureSource"].toString("unspecified"), gates["targetLayerDomainVerified"].toBool() ? "verified" : "blocked", gates["independentHeldOutVerified"].toBool() ? "verified" : "blocked")},
        {"Authentic dataset", QString("%1 · synthetic=%2").arg(dataset["datasetName"].toString(), dataset["syntheticDataUsed"].toBool() ? "true" : "false")},
        {"Global equivalence", gates["globalEquivalenceClaimed"].toBool() ? "true" : "false (excluded by proveKimiSwiGLURay)"},
        {"Staging status", staged ? QString("%1 (%2 B written, %3 B protected)").arg(r["staging"].toObject()["outputPath"].toString()).arg(r["staging"].toObject()["plannedBytes"].toDouble(), 0, 'f', 0).arg(r["staging"].toObject()["protectedBytes"].toDouble(), 0, 'f', 0) : (canStage ? "Dry-run verified (canStage=true)" : "Blocked: " + gates["blockReasons"].toArray().first().toString())}
    };
    for (int i = 0; i < rows.size(); ++i) {
        auto* k = new QTableWidgetItem(rows[i].first);
        auto* val = new QTableWidgetItem(rows[i].second);
        val->setToolTip(rows[i].second);
        table->setItem(i, 0, k);
        table->setItem(i, 1, val);
    }
    v->addWidget(table);
    v->addWidget(qwenWrapped(r["scope"].toString(), "small"));

    qwenCopyFooter(d, root, r, "Copy local SwiGLU folding receipt");
    boundedQwenDialog(d, 760, 520);
    d.exec();
}

void MainWindow::chooseKimiLocalFold() {
    if (!model_ || model_->stale || !model_->kimiLatentCapsule) return;
    const QString capsulePath = model_->path, expected = model_->manifestHash;
    const auto f = selectKimiLocalFiles(this, "Choose original Kimi shared BF16 adapter range");
    if (!f.valid()) return;
    const QString target = QFileDialog::getOpenFileName(this, "Choose native target SafeTensors checkpoint", {}, "SafeTensors (*.safetensors)");
    if (target.isEmpty()) return;
    const QString acts = QFileDialog::getOpenFileName(this, "Choose authentic target activation capture", {}, "Authentic activations (*.json)");
    if (acts.isEmpty()) return;
    bool ok = false;
    const int layer = QInputDialog::getInt(this, "Target layer", "Target SafeTensors layer index:", 0, 0, 256, 1, &ok);
    if (!ok) return;
    const int slot = QInputDialog::getInt(this, "Target expert slot", "Target SafeTensors expert slot:", 0, 0, 1024, 1, &ok);
    if (!ok) return;
    const double threshold = QInputDialog::getDouble(this, "Held-out relative L2 threshold", "Maximum allowed held-out relative L2 error:", 0.25, 0.001, 2.0, 4, &ok);
    if (!ok) return;
    const QString dst = QFileDialog::getSaveFileName(this, "Optional new staged SafeTensors checkpoint (Cancel for audit-only)", {}, "SafeTensors (*.safetensors)", nullptr, QFileDialog::DontConfirmOverwrite);
    auto r = std::make_shared<QJsonObject>();
    runJob("Fitting finite-domain local SwiGLU with empirical norm calibration…",
           [=](const Progress& pg) { *r = foldKimiLocalSwiGLU(capsulePath, f.index, f.config, f.header, f.slice, target, layer, slot, acts, threshold, false, dst, expected, pg); },
           [=](QString e) { if (!e.isEmpty()) { fail(e, false); return; } showKimiLocalFoldReceipt(*r, this); });
}

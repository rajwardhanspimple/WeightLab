void verifyKimiLocalFold(QApplication& app, const QString& tmpPath, const QString& proof) {
    QDir td(tmpPath);
    const QString sub = td.filePath("local-fold");
    assertTest(QDir().mkpath(sub), "create local-fold test dir");
    const auto receipt = verifyKimiLocalFoldCore(sub);
    assertTest(receipt["schema"].toString() == "weightlab.kimi-local-swiglu-fold-receipt/1", "local fold receipt schema");
    assertTest(receipt["canStage"].toBool() && receipt["staging"].toObject()["staged"].toBool(), "local fold staged receipt");

    bool uiOk = false;
    QTimer::singleShot(100, &app, [&] {
        auto* d = qobject_cast<QDialog*>(app.activeModalWidget());
        if (!d) return;
        QPushButton* copy = nullptr;
        QLabel* badge = nullptr;
        for (auto* b : d->findChildren<QPushButton*>())
            if (b->accessibleName() == "Copy local SwiGLU folding receipt") copy = b;
        for (auto* l : d->findChildren<QLabel*>())
            if (l->accessibleName() == "Local SwiGLU folding gate status") badge = l;
        if (copy && badge) {
            copy->click();
            const auto copied = QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object();
            uiOk = badge->text().contains("zero custom runtime operators") &&
                   copied == receipt &&
                   d->grab().save(QDir(proof).filePath("kimi-local-fold-receipt.png"));
        }
        d->reject();
    });
    showKimiLocalFoldReceipt(receipt);
    assertTest(uiOk, "Native local SwiGLU folding receipt UI rendering and clipboard copy");
}

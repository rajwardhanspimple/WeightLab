// Native controls for the optional, separately installed translation worker.
namespace {
void showExpertTranslation(QWidget *parent) {
    QDialog dialog(parent);
    dialog.setWindowTitle("WeightLab · Expert translation");
    auto *layout = new QVBoxLayout(&dialog);
    layout->addWidget(label("EXPERIMENTAL   /   NVFP4","eyebrow"));
    layout->addWidget(label("Replace one Qwen4 expert","hero"));
    auto *note = label("Stream contacts Hugging Face for the selected weights and metadata. "
                       "Apply and restore use local files. Each operation writes a new copy. "
                       "Install weightlab-translation into your Python environment first.","small");
    note->setWordWrap(true);
    layout->addWidget(note);
    auto *controls = new QWidget;
    layout->addWidget(controls);
    auto *form = new QFormLayout(controls);
    auto *donor = new QComboBox;
    donor->addItems({"DeepSeek V4.1 Flash","Kimi K3.1 Pro","Inkling 2 Small","Qwen4 35B-A3B"});
    const QStringList profiles{"deepseek","kimi","inkling","qwen4"};
    form->addRow("&Donor",donor);
    auto number = [&](const QString &title,int high) {
        auto *box = new QSpinBox;
        box->setRange(0,high);
        form->addRow(title,box);
        return box;
    };
    auto *layer = number("Donor &layer",39);
    layer->setValue(6);
    auto *expert = number("Donor &expert",383);
    auto *target = number("&Qwen4 layer",39);
    auto *slot = number("Replace &slot",255);
    slot->setValue(174);
    auto *method = new QComboBox;
    method->addItems({"Automatic refit","Whole-expert learning"});
    form->addRow("&Method",method);
    QObject::connect(donor,qOverload<int>(&QComboBox::currentIndexChanged),&dialog,[&](int index) {
        layer->setRange(index==1?1:0,index==1?92:39);
        layer->setValue(index==1?1:index==3?0:6);
        expert->setMaximum(index==1?895:index==3?255:383);
        expert->setValue(index==3?58:0);
    });
    auto *row = new QHBoxLayout;
    auto *create = button("Stream and translate","primary");
    auto *apply = button("Apply patch");
    auto *restore = button("Restore original");
    for (auto *b : {create,apply,restore}) {
        b->setAutoDefault(false);
        row->addWidget(b);
    }
    form->addRow(row);
    auto *strategy = new QComboBox;
    strategy->addItems({"First passing blend","Search six blends on training rows"});
    form->addRow("Expert Zero &strategy",strategy);
    auto *zero = button("Train Expert Zero · compare outputs on layer 0");
    zero->setAutoDefault(false);
    form->addRow(zero);
    QObject::connect(target,qOverload<int>(&QSpinBox::valueChanged),zero,[zero](int n) {
        zero->setEnabled(n==0);
    });
    auto *simulate = button("Simulate layer 0 · stream 6,144 token inputs");
    simulate->setAutoDefault(false);
    form->addRow(simulate);
    auto *log = new QPlainTextEdit;
    log->setReadOnly(true);
    log->setAccessibleName("Translation result");
    log->setPlainText("Expert Zero streams 6,144 inputs and checks the trained expert before export. Skill gains are untested.");
    layout->addWidget(log,1);
    auto *close = button("Close");
    layout->addWidget(close);
    QProcess worker;
    auto run = [&](QStringList args, bool trainZero=false) {
        controls->setEnabled(false);
        close->setText("Cancel and close");
        log->setPlainText("Checking formats and processing the selected slot…");
        auto env = QProcessEnvironment::systemEnvironment();
        env.insert("OPENBLAS_NUM_THREADS","2");
        worker.setProcessEnvironment(env);
#ifdef Q_OS_WIN
        const QString executable = "python.exe";
#else
        const QString executable = "python3";
#endif
        worker.start(qEnvironmentVariable("WEIGHTLAB_PYTHON",executable),
                     QStringList{"-I","-m",trainZero?"weightlab_translation.expert_zero":"weightlab_translation"} + args);
    };
    QObject::connect(&worker,&QProcess::errorOccurred,&dialog,[&](QProcess::ProcessError err) {
        if (err == QProcess::FailedToStart) {
            log->setPlainText("Set WEIGHTLAB_PYTHON to the Python executable with weightlab-translation installed.");
            controls->setEnabled(true);
            close->setText("Close");
        }
    });
    QObject::connect(&worker,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),&dialog,
                     [&](int code,QProcess::ExitStatus status) {
        controls->setEnabled(true);
        close->setText("Close");
        const auto result = QJsonDocument::fromJson(worker.readAllStandardOutput()).object();
        const auto error = QString::fromUtf8(worker.readAllStandardError()).trimmed();
        if (code || status != QProcess::NormalExit || result.isEmpty()) {
            log->setPlainText(error.isEmpty() ? "Worker failed. Check the Python installation and memory." : error);
        } else if (result.contains("replayScore")) {
            const auto router = result["router"].toObject();
            auto summary = QString("Held-out hits %1 → %2 of %3. Whole model unscored.\n")
                .arg(router["beforeHits"].toInt()).arg(router["hits"].toInt()).arg(result["holdoutRows"].toInt());
            if (result["status"].toString()=="blocked") {
                summary += "Blocked";
                for (const auto &reason : result["blocks"].toArray()) summary += " · "+reason.toString();
            } else {
                summary += "Experimental replay stability "+QString::number(result["replayScore"].toDouble())+"/100";
            }
            const auto scores = result["comparison"].toObject();
            if (!scores.isEmpty()) {
                summary += "\nOutput error against mapped donor (lower is closer)";
                for (QString key : {"original","refit","expertZero","stabilized"})
                    if (scores.contains(key))
                        summary += "\n"+key+"  "+QString::number(scores[key].toObject()["relativeL2"].toDouble(),'f',4);
            }
            log->setPlainText(summary+"\n"+worker.arguments().last());
        } else if (result.contains("output")) {
            log->setPlainText("Verified copy\n"+result["output"].toString()+"\nSHA-256 "+result["sha256"].toString());
        } else {
            QString report = "Experimental candidate · skill untested\n"+worker.arguments().last();
            const auto projections = result["projections"].toObject();
            for (QString key : {"gate","up","down"})
                report += "\n"+key+" packing error "+QString::number(
                    100*projections[key].toObject()["packingRelativeL2"].toDouble(),'f',2)+"%";
            log->setPlainText(report);
        }
    });
    QObject::connect(create,&QPushButton::clicked,&dialog,[&] {
        auto folder = QFileDialog::getExistingDirectory(&dialog,"Choose parent directory for new translation");
        if (folder.isEmpty()) return;
        auto out = QDir(folder).filePath("translation-"+QUuid::createUuid().toString(QUuid::WithoutBraces));
        bool kimi = donor->currentIndex()==1;
        run({"translate","--source",profiles.at(donor->currentIndex()),"--layer",layer->text(),"--expert",expert->text(),
             "--target-layer",target->text(),"--slot",slot->text(),"--method",method->currentIndex()?"learn":"auto",
             "--skill",kimi?"three-d":"reasoning","--out",out});
    });
    QObject::connect(zero,&QPushButton::clicked,&dialog,[&] {
        auto folder = QFileDialog::getExistingDirectory(&dialog,"Choose parent directory for Expert Zero");
        if (folder.isEmpty()) return;
        bool kimi = donor->currentIndex()==1;
        QStringList args{"--source",profiles.at(donor->currentIndex()),"--layer",layer->text(),"--expert",expert->text(),
                         "--slot",slot->text(),"--skill",kimi?"three-d":"reasoning"};
        args << "--compare-refit";
        if (strategy->currentIndex()) args << "--search-blends";
        if (QMessageBox::question(&dialog,"Expert Zero","Try adjusting one router row using response strength?",
                                  QMessageBox::Yes|QMessageBox::No,QMessageBox::No)==QMessageBox::Yes)
            args << "--tune-router";
        args << "--out" << QDir(folder).filePath("expert-zero-"+QUuid::createUuid().toString(QUuid::WithoutBraces));
        run(args,true);
    });
    QObject::connect(simulate,&QPushButton::clicked,&dialog,[&] {
        auto patch = QFileDialog::getOpenFileName(&dialog,"Select a layer-zero patch",{},"WeightLab (*.moepatch)");
        if (patch.isEmpty()) return;
        QStringList args{"simulate",patch,"--stream"};
        if (QMessageBox::question(&dialog,"Student training","Train a fresh student from the donor archive?")==QMessageBox::Yes) {
            auto source = QFileDialog::getOpenFileName(&dialog,"Select matching donor",{},"Donor (*.moex)");
            if (source.isEmpty()) return;
            args << "--student" << source;
        }
        if (QMessageBox::question(&dialog,"Router","Try a bounded router adjustment? This uses response strength as a proxy.",
                                  QMessageBox::Yes|QMessageBox::No,QMessageBox::No)==QMessageBox::Yes) args << "--tune-router";
        auto folder = QFileDialog::getExistingDirectory(&dialog,"Choose parent directory for simulation");
        if (folder.isEmpty()) return;
        args << "--out" << QDir(folder).filePath("simulation-"+QUuid::createUuid().toString(QUuid::WithoutBraces));
        run(args);
    });
    auto copy = [&](QString op) {
        auto patch = QFileDialog::getOpenFileName(&dialog,"Select patch",{},"WeightLab (*.moepatch *.moeimplant)");
        if (patch.isEmpty()) return;
        auto file = QFileDialog::getOpenFileName(&dialog,op=="apply"?"Select original shard":"Select patched shard",
                                                 {},"Checkpoint (*.safetensors *.gguf)");
        if (file.isEmpty()) return;
        auto output = QFileDialog::getSaveFileName(&dialog,"Save as a new file");
        if (!output.isEmpty()) run({op,patch,file,output});
    };
    QObject::connect(apply,&QPushButton::clicked,&dialog,[&]{copy("apply");});
    QObject::connect(restore,&QPushButton::clicked,&dialog,[&]{copy("rollback");});
    QObject::connect(close,&QPushButton::clicked,&dialog,&QDialog::reject);
    dialog.resize(560,590);
    dialog.exec();
    if (worker.state()!=QProcess::NotRunning) {
        worker.kill();
        worker.waitForFinished();
    }
}
}

namespace {
QString armLabel(const QString&key){static const QMap<QString,QString> known{{"baseline","Baseline"},{"identity","Identity control"},{"sameModelDonor","Same-model donor"},{"candidate","Candidate"}};return known.value(key,key);}
class ContrastPlot final:public QWidget{
public:
    explicit ContrastPlot(QWidget*p=nullptr):QWidget(p){setMinimumHeight(100);setAccessibleName("Paired gain intervals and zero reference");}
    void display(const EvidenceSlice&s,bool usable){
        data_=s.contrasts;usable_=usable;setMinimumHeight(qMax(102,data_.size()*30+39));
        QStringList accessibility;for(const auto&c:data_)accessibility<<armLabel(c.treatment)+" versus "+armLabel(c.reference)+" "+QString::number(c.gain,'g',7)+(c.hasInterval?QString(" [%1, %2]").arg(c.low,0,'g',7).arg(c.high,0,'g',7):" interval unavailable");
        setAccessibleDescription(usable?accessibility.join("; "):"Identity control failed; comparisons withheld.");update();
    }
protected:
    void paintEvent(QPaintEvent*)override{QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#101e2c"));
        if(!usable_){p.setPen(Muted);p.drawText(rect(),Qt::AlignCenter,"Comparisons withheld: identity control failed.");return;}
        double bound=0;for(const auto&c:data_){bound=qMax(bound,std::abs(c.gain));if(c.hasInterval)bound=qMax(bound,qMax(std::abs(c.low),std::abs(c.high)));}if(bound==0)bound=1;
        int labels=qMin(226,qMax(95,width()/3));int left=labels+12,right=width()-12;double mid=(left+right)*.5;
        auto x=[&](double a){return mid+(a/bound)*(right-left)*.47;};
        p.setFont(uiFont(8));p.setPen(QPen(Border,1));p.drawLine(QPointF(mid,10),QPointF(mid,height()-19));p.setPen(Muted);p.drawText(QRectF(mid-20,height()-18,40,16),Qt::AlignCenter,"0");
        QFontMetrics fm(p.font());int row=0;for(const auto&c:data_){int y=19+(row++)*30;QString text=armLabel(c.treatment)+" / "+armLabel(c.reference);
            p.setPen(Ink);p.drawText(QRect(6,y-9,labels-5,18),Qt::AlignLeft|Qt::AlignVCenter,fm.elidedText(text,Qt::ElideRight,labels-6));
            QColor tone=!c.hasInterval?Muted:c.low>0?Accent:c.high<0?QColor("#f2ac85"):QColor("#8fb0ff");p.setPen(QPen(tone,2));
            if(c.hasInterval){p.drawLine(QPointF(x(c.low),y),QPointF(x(c.high),y));p.drawLine(QPointF(x(c.low),y-4),QPointF(x(c.low),y+4));p.drawLine(QPointF(x(c.high),y-4),QPointF(x(c.high),y+4));}
            p.setBrush(tone);p.drawEllipse(QPointF(x(c.gain),y),3.3,3.3);}
    }
private:QVector<EvidenceContrast> data_;bool usable_=false;
};
}
#include "../routing/observed-routes-view.inc"
void showEvidenceDialog(const EvidenceReport&r,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("WeightLab · Evidence Desk");d.setAccessibleName("Local evaluation report");auto*lay=new QVBoxLayout(&d);lay->setContentsMargins(16,12,16,12);
    lay->addWidget(label("EVIDENCE DESK   /   IMPORTED MEASUREMENTS","eyebrow"));lay->addWidget(label(r.dataset,"hero"));
    auto*headline=label(r.identity?"Identity control passed in report":"Identity control failed · comparisons withheld",r.identity?"badge":"neutralBadge");lay->addWidget(headline);auto*outcome=label("","neutralBadge");outcome->setWordWrap(true);outcome->setAccessibleName("Imported evidence interpretation");lay->addWidget(outcome);
    if(!r.routes.isEmpty()){auto*routes=new QPushButton("Explore observed routing…");routes->setAccessibleName("Explore observed routing");lay->addWidget(routes);QObject::connect(routes,&QPushButton::clicked,&d,[&]{showObservedRoutes(r,&d);});}else if(!r.routeError.isEmpty()){auto*invalid=label("Routing diagnostics withheld: "+r.routeError,"small");invalid->setWordWrap(true);lay->addWidget(invalid);}
    auto*scroll=new QScrollArea;scroll->setWidgetResizable(true);auto*body=new QWidget;auto*sl=new QVBoxLayout(body);sl->setContentsMargins(8,7,8,7);sl->setSpacing(8);
    auto*scope=new QComboBox;scope->setAccessibleName("Holdout domain");for(const auto&s:r.slices)scope->addItem(s.name);sl->addWidget(scope);
    auto*sampleLabel=label("","small");sl->addWidget(sampleLabel);
    auto*arms=new QTableWidget;arms->setAccessibleName("Recorded scores by condition");arms->setColumnCount(3);arms->setHorizontalHeaderLabels({"Condition","Mean NLL ↓","Perplexity ↓"});arms->verticalHeader()->hide();arms->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);arms->setEditTriggers(QAbstractItemView::NoEditTriggers);sl->addWidget(arms);
    sl->addWidget(label("Paired gain · reference NLL minus treatment NLL","section"));auto*plot=new ContrastPlot;sl->addWidget(plot);
    auto*interpret=label("","small");interpret->setWordWrap(true);sl->addWidget(interpret);
    QString detailText=QString("Runtime: %1\n%2 (%3%); %4.\nSource: %5 · %6. Imported results, not a fresh run.").arg(r.runtime,r.method).arg(r.confidence*100,0,'g',5).arg(r.adjusted?"multiplicity adjusted":"no multiplicity adjustment",r.filename,r.provenance);
    if(!r.checkpointProvenance.isEmpty()){
        auto cand=r.checkpointProvenance["candidate"].toObject(),base=r.checkpointProvenance["baseline"].toObject();
        detailText+=QString("\nVerified checkpoint SHA-256 · candidate config %1… · baseline config %2… · %3 shard(s)").arg(cand["configSha256"].toString().left(12),base["configSha256"].toString().left(12)).arg(cand["shardHashes"].toObject().size());
    }
    if(!r.layerTelemetry.isEmpty())detailText+=QString(" · %1 layer telemetry record(s)").arg(r.layerTelemetry.size());
    auto*details=label(detailText,"small");details->setWordWrap(true);sl->addWidget(details);
    scroll->setWidget(body);lay->addWidget(scroll,1);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy comparison values",QDialogButtonBox::ActionRole);
    auto text=[&]{const auto&s=r.slices[scope->currentIndex()];QStringList lines{s.name,QString("%1 independent groups; %2 scored tokens").arg(s.groups).arg(s.tokens)};if(!r.identity){lines<<"Identity failed; contrasts withheld.";return lines.join("\n");}
        for(const auto&c:s.contrasts)lines<<QString("%1 versus %2: %3 · %4").arg(armLabel(c.treatment),armLabel(c.reference)).arg(c.gain,0,'g',10).arg(c.hasInterval?QString("[%1, %2]").arg(c.low,0,'g',10).arg(c.high,0,'g',10):"interval unavailable");
        return lines.join("\n");};
    auto draw=[&]{const auto&s=r.slices[scope->currentIndex()];sampleLabel->setText(QString("%1 independent groups · %2 scored tokens per reported condition").arg(s.groups).arg(s.tokens));arms->setRowCount(s.arms.size());int i=0;
        QStringList order{"baseline","identity","sameModelDonor","candidate"};for(const auto&k:s.arms.keys())if(!order.contains(k))order<<k;
        for(const auto&k:order)if(s.arms.contains(k)){auto a=s.arms[k];QStringList c{armLabel(k),QString::number(a.first,'f',5),QString::number(a.second,'f',5)};for(int j=0;j<3;++j)arms->setItem(i,j,new QTableWidgetItem(c[j]));arms->setRowHeight(i,24);++i;}
        arms->setFixedHeight(qMin(242,arms->horizontalHeader()->height()+26*i+5));plot->display(s,r.identity);bool allCross=true,missing=false;
        for(const auto&c:s.contrasts)if(!c.hasInterval)missing=true;else if(c.low>0||c.high<0)allCross=false;
        const QString verdict=!r.identity?"Identity failed · do not compare":missing?"Uncertainty missing for at least one contrast":allCross?"No contrast establishes an improvement":"At least one interval excludes zero · holdout only";
        outcome->setText("IMPORTED · NOT RERUN   /   "+verdict);interpret->setText(!r.identity?"Do not interpret scores as a treatment comparison.":allCross&&!missing?"Every displayed interval includes zero. This holdout does not establish that a replacement improved quality.":"Positive gain favors the treatment on this holdout only. Missing intervals do not establish a direction.");};
    QObject::connect(scope,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){draw();});QObject::connect(copy,&QPushButton::clicked,&d,[&]{QApplication::clipboard()->setText(text());});
    QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);lay->addWidget(buttons);draw();
    auto*screen=QGuiApplication::primaryScreen();auto avail=screen?screen->availableGeometry().size():QSize(850,690);d.resize(qMin(780,avail.width()-32),qMin(680,avail.height()-60));d.exec();
}

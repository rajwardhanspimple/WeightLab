// A common 0–100% position scale is deliberately retained across scopes and arms.
class RouteBands final : public QWidget {
    QJsonArray counts_; double positions_=1; int selected_=0;std::function<void(int)>pick_;
    int first()const{return selected_/16*16;}
    QRectF canvas()const{return QRectF(48,24,qMax(1,width()-64),qMax(1,height()-52));}
    int at(const QPoint&p)const{auto r=canvas();if(!r.contains(p)||counts_.isEmpty())return -1;int i=first()+int((p.x()-r.left())/(r.width()/16));return i>=first()&&i<qMin(first()+16,counts_.size())?i:-1;}
public:
    RouteBands(std::function<void(int)>pick,QWidget*parent=nullptr):QWidget(parent),pick_(std::move(pick)){setAccessibleName("Observed assignment bars");setMinimumHeight(120);setMouseTracking(true);}
    void showData(QJsonArray c,double p,int selected){counts_=std::move(c);positions_=p;selected_=selected;setAccessibleDescription(counts_.isEmpty()?"Per-expert histogram not recorded in this scope":QString("Experts %1–%2, share of recorded positions; selected expert %3").arg(first()).arg(qMin(first()+15,counts_.size()-1)).arg(selected));update();}
protected:
    void paintEvent(QPaintEvent*)override{QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#0d1c29"));p.setFont(uiFont(8));
        if(counts_.isEmpty()){p.setPen(Muted);p.drawText(rect().adjusted(12,2,-12,-2),Qt::AlignCenter|Qt::TextWordWrap,"Per-expert counts were not recorded for this scope.\nOnly the reported target is shown below.");return;}
        const auto r=canvas();const qreal dx=r.width()/16;p.setPen(Ink);p.drawText(QRect(9,1,width()-18,20),Qt::AlignLeft|Qt::AlignVCenter,"SHARE OF RECORDED POSITIONS  /  FIXED SCALE");
        for(int z:{0,50,100}){qreal y=r.bottom()-r.height()*z/100.;p.setPen(QPen(Border,1));p.drawLine(QPointF(r.left(),y),QPointF(r.right(),y));p.setPen(Muted);p.drawText(QRectF(1,y-8,42,16),Qt::AlignRight|Qt::AlignVCenter,QString::number(z)+"%");}
        for(int i=first();i<qMin(first()+16,counts_.size());++i){const int j=i-first();qreal cx=r.left()+(j+.5)*dx,w=dx*.58,n=counts_[i].toDouble(),h=r.height()*n/positions_,y=r.bottom()-h;
            const bool active=i==selected_;QColor color=active?QColor("#71e6ca"):QColor("#7396e0");p.setPen(Qt::NoPen);
            if(active)p.fillRect(QRectF(cx-dx*.48,r.top(),dx*.96,r.height()+3),QColor(93,200,181,24));
            if(h>0){qreal depth=qMin(qMin(3.,w*.22),h*.45);p.fillRect(QRectF(cx-w/2,y+depth,w,h-depth),color.darker(115));QPolygonF top;top<<QPointF(cx-w/2,y+depth)<<QPointF(cx-w/2+depth,y)<<QPointF(cx+w/2+depth,y)<<QPointF(cx+w/2,y+depth);p.setBrush(color.lighter(130));p.drawPolygon(top);
                QPolygonF side;side<<QPointF(cx+w/2,y+depth)<<QPointF(cx+w/2+depth,y)<<QPointF(cx+w/2+depth,r.bottom()-depth)<<QPointF(cx+w/2,r.bottom());p.setBrush(color.darker(150));p.drawPolygon(side);}
            else{p.setPen(QPen(color,2));p.drawLine(QPointF(cx-w/2,r.bottom()),QPointF(cx+w/2,r.bottom()));}
            p.setPen(active?Accent:Muted);p.drawText(QRectF(cx-dx*.5,r.bottom()+4,dx,19),Qt::AlignCenter,QString::number(i));}
    }
    void mouseMoveEvent(QMouseEvent*e)override{int i=at(e->pos());setCursor(i>=0?Qt::PointingHandCursor:Qt::ArrowCursor);if(i>=0)QToolTip::showText(e->globalPos(),QString("Expert %1 · %2 / %3 recorded positions").arg(i).arg(counts_[i].toDouble(),0,'f',0).arg(positions_,0,'f',0),this);else QToolTip::hideText();}
    void mousePressEvent(QMouseEvent*e)override{if(e->button()==Qt::LeftButton){int i=at(e->pos());if(i>=0){pick_(i);return;}}QWidget::mousePressEvent(e);}
};
void showObservedRoutes(const EvidenceReport&r,QWidget*parent){
    require(!r.routes.isEmpty(),r.routeError.isEmpty()?"No recorded routing diagnostics in this report":r.routeError);const auto obs=r.routes;const auto slices=obs["slices"].toArray();const int target=obs["targetSlot"].toInt(),count=obs["expertCount"].toInt();
    QDialog d(parent);d.setWindowTitle("WeightLab · Observed routing");d.setAccessibleName("Observed routing inspector");auto*lay=new QVBoxLayout(&d);lay->setContentsMargins(14,10,14,10);lay->setSpacing(5);
    lay->addWidget(label("ROUTING OBSERVATORY    /    IMPORTED · NOT RERUN","eyebrow"));lay->addWidget(label(QString("Layer %1   /   %2 experts   /   top %3").arg(obs["layer"].toInt()).arg(count).arg(obs["topK"].toInt()),"hero"));
    auto*context=label(r.identity?"Recorded assignments, not a quality score. No per-token route order is inferred.":"Identity failed. Baseline counts only; treatment comparisons withheld.","neutralBadge");context->setWordWrap(true);lay->addWidget(context);
    auto*line=new QHBoxLayout;auto*scope=new QComboBox;scope->setAccessibleName("Observed routing scope");for(auto s:slices)scope->addItem(s.toObject()["scope"].toString());line->addWidget(scope,2);
    auto*arm=new QComboBox;arm->setAccessibleName("Observed routing condition");auto arms=slices[0].toObject()["arms"].toObject();QStringList keys{"baseline","identity","sameModelDonor","candidate"};for(auto k:arms.keys())if(!keys.contains(k))keys<<k;for(auto k:keys)if(arms.contains(k))arm->addItem(armLabel(k),k);line->addWidget(arm,1);lay->addLayout(line);
    auto*denom=label("","small");denom->setAccessibleName("Routing denominators");denom->setWordWrap(true);lay->addWidget(denom);
    auto*slot=new QSpinBox;slot->setAccessibleName("Observed expert slot");slot->setRange(0,count-1);slot->setValue(target);
    auto*bars=new RouteBands([&](int i){slot->setValue(i);});lay->addWidget(bars,1);
    auto*nav=new QHBoxLayout;auto*prev=new QPushButton("‹ 16");auto*next=new QPushButton("16 ›");prev->setAccessibleName("Previous sixteen experts");next->setAccessibleName("Next sixteen experts");nav->addWidget(label("EXPERT","eyebrow"));nav->addWidget(slot);nav->addWidget(prev);nav->addWidget(next);auto*jump=new QPushButton(QString("Target · %1").arg(target));nav->addWidget(jump);nav->addStretch();lay->addLayout(nav);
    auto*detail=label("","small");detail->setWordWrap(true);detail->setAccessibleName("Observed expert counts");lay->addWidget(detail);auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy observed counts",QDialogButtonBox::ActionRole);lay->addWidget(buttons);
    QJsonObject selection;int remembered=target;bool wasFull=true;
    auto draw=[&]{const auto s=slices[scope->currentIndex()].toObject(),a=s["arms"].toObject()[arm->currentData().toString()].toObject();const auto c=a["counts"].toArray();const bool full=a["perExpertAvailable"].toBool();int i=slot->value();
        {QSignalBlocker b(slot);if(!full){if(wasFull)remembered=i;i=target;slot->setValue(i);}else if(!wasFull){i=remembered;slot->setValue(i);}}
        wasFull=full;slot->setEnabled(full);prev->setEnabled(full&&i>=16);next->setEnabled(full&&(i/16+1)*16<count);jump->setEnabled(full&&i!=target);
        double pos=s["routePositions"].toDouble(),assign=a["assignments"].toDouble(),n=full?c.at(i).toDouble():a["targetCount"].toDouble();bars->showData(c,pos,i);
        denom->setText(QString("%1 independent groups · %2 recorded positions · %3 assignments · %4 scored tokens / arm").arg(s["groups"].toDouble(),0,'f',0).arg(pos,0,'f',0).arg(assign,0,'f',0).arg(s["scoredTokensPerArm"].toDouble(),0,'f',0));
        const QString share=assign?QString::number(100*n/assign,'f',2)+"%":"unavailable (no assignments)";
        detail->setText(QString("Expert %1%2 · %3 assignments\n%4% of recorded positions   /   %5 of assignments").arg(i).arg(i==target?" · recorded target":"").arg(n,0,'f',0).arg(100*n/pos,0,'f',2).arg(share));
        selection={{"source","Imported routing counts; not rerun; not model quality"},{"reportFileSHA256",r.reportFileHash},{"reportedInputSHA256",r.inputHash},{"scope",s["scope"]},{"condition",arm->currentData().toString()},{"layer",obs["layer"]},{"expert",i},{"recordedTarget",i==target},{"groups",s["groups"]},{"routePositions",pos},{"assignments",assign},{"scoredTokensPerArm",s["scoredTokensPerArm"]},{"expertAssignments",n},{"fractionOfPositions",n/pos},{"fractionOfAssignments",assign?QJsonValue(n/assign):QJsonValue(QJsonValue::Null)},{"perExpertHistogramAvailable",full}};
    };
    QObject::connect(scope,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){draw();});QObject::connect(arm,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){draw();});QObject::connect(slot,QOverload<int>::of(&QSpinBox::valueChanged),&d,[&](int){draw();});
    QObject::connect(prev,&QPushButton::clicked,&d,[&]{slot->setValue(qMax(0,slot->value()-16));});QObject::connect(next,&QPushButton::clicked,&d,[&]{slot->setValue(qMin(count-1,slot->value()+16));});QObject::connect(jump,&QPushButton::clicked,&d,[&]{slot->setValue(target);});
    QObject::connect(copy,&QPushButton::clicked,&d,[&]{QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(selection).toJson(QJsonDocument::Indented)));});
    QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);draw();auto screen=QGuiApplication::primaryScreen();QSize avail=screen?screen->availableGeometry().size():QSize(800,650);d.resize(qMin(800,avail.width()-38),qMin(540,avail.height()-66));d.exec();
}

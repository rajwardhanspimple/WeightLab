// Same checkpoint, two layouts. Both store a camera snapshot, never two independent
// interpretations of topology. Each geometry fits its own bounds before shared zoom.
class LinkedAtlasDialog final:public QDialog{
public:std::function<void(int)> layoutForWidth;
    explicit LinkedAtlasDialog(QWidget*p):QDialog(p){}
protected:void resizeEvent(QResizeEvent*ev)override{QDialog::resizeEvent(ev);if(layoutForWidth)layoutForWidth(ev->size().width());}
};
class ElidedAtlasSource final:public QLabel{
    const QString name_;
    void fit(){setText(fontMetrics().elidedText(name_,Qt::ElideMiddle,qMax(0,contentsRect().width()-2*margin()-2)));}
public:ElidedAtlasSource(const QString&name,const QString&path):QLabel(),name_(name){setObjectName("hero");setTextFormat(Qt::PlainText);setToolTip(path);setAccessibleName("Linked atlas source");setAccessibleDescription(path);setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);setText(name);}
protected:void resizeEvent(QResizeEvent*e)override{QLabel::resizeEvent(e);fit();}void showEvent(QShowEvent*e)override{QLabel::showEvent(e);fit();}
};
void showLinkedAtlas(const Model&m,int selected,AtlasCamera initial,int separation,QWidget*parent){
    require(!m.layers.isEmpty()&&!m.stale,"A current checkpoint with scoped tensor groups is required");
    LinkedAtlasDialog d(parent);d.setWindowTitle("WeightLab · Linked atlas");d.setAccessibleName("Linked Stack and Exploded atlas");
    auto*v=new QVBoxLayout(&d);v->setContentsMargins(9,6,9,6);v->setSpacing(3);
    auto*tag=label("LINKED ATLAS  /  ONE CHECKPOINT","eyebrow");v->addWidget(tag);
    const QString folder=QFileInfo(m.path).dir().dirName();auto*source=new ElidedAtlasSource(folder.isEmpty()?m.filename:folder+" / "+m.filename,QFileInfo(m.path).absoluteFilePath());v->addWidget(source);
    auto*strip=new QHBoxLayout;strip->setSpacing(4);auto*group=new QComboBox;group->setAccessibleName("Shared scoped atlas selection");group->setMinimumContentsLength(8);group->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);group->setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Preferred);for(auto i=m.layers.cbegin();i!=m.layers.cend();++i)group->addItem(m.groupLabel(i.key()),i.key());int at=group->findData(selected);group->setCurrentIndex(qMax(at,0));strip->addWidget(group,1);
    auto*choose=new QComboBox;choose->setAccessibleName("Compact linked atlas layout");choose->addItems({"Stack","Exploded"});strip->addWidget(choose);auto*fit=button("Fit both");fit->setAccessibleName("Fit linked atlas cameras");strip->addWidget(fit);v->addLayout(strip);
    auto*field=new QWidget;auto*h=new QHBoxLayout(field);h->setSpacing(4);h->setContentsMargins(0,0,0,0);
    auto*left=new AtlasViewport,*right=new AtlasViewport;left->setProperty("linkedStackLegend",true);left->setAccessibleName("Linked Stack viewport");right->setAccessibleName("Linked Exploded viewport");for(auto*p:{left,right}){p->setMinimumSize(190,140);p->setModel(&m);p->setSeparation(separation);h->addWidget(p,1);}
    left->setMode(ViewMode::Stack);right->setMode(ViewMode::Exploded);left->adoptCamera(initial);right->adoptCamera(initial);v->addWidget(field,1);
    auto*summary=label("","small");summary->setTextFormat(Qt::PlainText);summary->setWordWrap(true);summary->setAccessibleName("Linked atlas exact group counts");v->addWidget(summary);
    auto*note=label("One camera; each layout fits its own bounds. Slabs group stored tensor roles, not signal flow.","small");if(m.layers.size()>128)note->setText("One camera; each layout fits its own bounds. More than 128 scoped groups: slabs summarize consecutive groups. Click selects the first group; use the selector for any exact group.");note->setWordWrap(true);v->addWidget(note);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy comparison",QDialogButtonBox::ActionRole);v->addWidget(buttons);
    auto sync=[&](AtlasViewport*other,AtlasCamera c){other->adoptCamera(c);};left->onCamera=[&](AtlasCamera c){sync(right,c);};right->onCamera=[&](AtlasCamera c){sync(left,c);};
    auto selection=[&]{int g=group->currentData().toInt();left->setSelection(g,-1);right->setSelection(g,-1);const auto&s=m.layerStats[g];summary->setText(QString("%1  ·  %2 stored tensors  ·  %3 roles  ·  %4").arg(m.groupLabel(g)).arg(m.layers[g].size()).arg(s.roleCounts.size()).arg(humanBytes(s.bytes)));};
    auto picked=[&](int g,int){int i=group->findData(g);if(i>=0)group->setCurrentIndex(i);};left->onPick=picked;right->onPick=picked;
    QObject::connect(group,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){selection();});
    QObject::connect(fit,&QPushButton::clicked,&d,[&]{left->resetCamera();});
    auto responsive=[&](int width){bool compact=width<1000||d.height()<420;choose->setVisible(compact);left->setVisible(!compact||choose->currentIndex()==0);right->setVisible(!compact||choose->currentIndex()==1);left->setFocusPolicy(left->isHidden()?Qt::NoFocus:Qt::StrongFocus);right->setFocusPolicy(right->isHidden()?Qt::NoFocus:Qt::StrongFocus);};
    QObject::connect(choose,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){responsive(d.width());});d.layoutForWidth=responsive;
    QObject::connect(copy,&QPushButton::clicked,&d,[&]{
        int g=group->currentData().toInt();const auto&s=m.layerStats[g];auto cam=left->camera();QJsonObject byRole;for(auto i=s.roleCounts.cbegin();i!=s.roleCounts.cend();++i)byRole[i.key()]=QJsonObject{{"tensors",i.value()},{"bytes",QString::number(s.roleBytes[i.key()])}};
        auto z=QJsonObject{{"schema","weightlab.linked-atlas/1"},{"sourceFilename",m.filename},{"sourceHeaderFingerprint",m.headerHash},
            {"sourceFormat",m.format},{"scopedGroup",m.groupLabel(g)},{"groupKey",g},{"storedTensorCount",m.layers[g].size()},{"storedBytes",QString::number(s.bytes)},{"roles",byRole},
            {"camera",QJsonObject{{"yaw",cam.yaw},{"pitch",cam.pitch},{"zoom",cam.zoom},{"explodedSeparation",separation}}},
            {"layoutMode",choose->isVisible()?"compact alternate":"side by side"},{"bounds","Each layout independently fits its projected geometry before the shared relative zoom."},
            {"scope","Two views of the same descriptor snapshot; names, role classification and byte counts are not an execution graph, parameter equality across models or neural activity."}};
        QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(z).toJson()));
    });QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);
    selection();auto*screen=QGuiApplication::primaryScreen();auto size=screen?screen->availableGeometry().size():QSize(1150,785);if(parent&&parent->width()>270&&parent->height()>230)size=size.boundedTo(parent->size());
    d.resize(qMax(320,qMin(1350,size.width()-20)),qMax(290,qMin(730,size.height()-42)));responsive(d.width());d.exec();
}

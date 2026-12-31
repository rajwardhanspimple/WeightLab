#include "../../catalog/catalog-finder.inc"
namespace{
class CatalogAtlas final:public QWidget{
public:explicit CatalogAtlas(const CatalogData&c):data(c){setMinimumSize(260,150);setMouseTracking(true);setAccessibleName("Shard membership isometric atlas");}
    void select(int g,int s){group=g;shard=s;update();}std::function<void(int,int)>picked;
protected:
    struct Hit{QPainterPath polygon;int g,s;};QVector<Hit>hits;
    void paintEvent(QPaintEvent*)override{
        QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.fillRect(rect(),QColor("#10202b"));hits.clear();
        const int firstG=(group/12)*12,firstS=(shard/12)*12,G=qMin(12,data.groups.size()-firstG),S=qMin(12,data.shards.size()-firstS);
        if(G<=0||S<=0)return;
        const double sx=qMin(24.,(width()-28.)/(G+S+1.)),sy=qMin(sx*.43,(height()-80.)/(G+S+3.));double maxZ=qMin(54.,qMax(16.,height()*.24));
        const double x0=(width()-(S-G)*sx)*.5,y0=33.+maxZ;
        p.setFont(uiFont(8));p.setPen(Muted);p.drawText(QRect(8,2,width()-16,14),Qt::AlignLeft,QString("↙ Groups %1–%2   /   ↘ Shards %3–%4").arg(firstG+1).arg(firstG+G).arg(firstS+1).arg(firstS+S));
        p.drawText(QRect(8,16,width()-16,15),Qt::AlignLeft,"Height = log indexed name count");
        for(int sum=0;sum<G+S-1;++sum)for(int row=0;row<G;++row){const int col=sum-row;if(col<0||col>=S)continue;int gi=firstG+row,si=firstS+col;
            auto it=data.cells.constFind(catalogCell(gi,si));int names=it==data.cells.cend()?0:it.value().size();bool selected=gi==group&&si==shard;double x=x0+(col-row)*sx,y=y0+(row+col)*sy;
            double z=names?3+(maxZ-3)*std::log1p(double(names))/std::log1p(double(qMax(1,data.largestCell))):0;QPointF back(x,y),right(x+sx*.93,y+sy*.93),front(x,y+sy*1.86),left(x-sx*.93,y+sy*.93),up(0,-z);
            QPolygonF top;top<<(back+up)<<(right+up)<<(front+up)<<(left+up);QPolygonF west;west<<(left+up)<<(front+up)<<front<<left;QPolygonF east;east<<(front+up)<<(right+up)<<right<<front;
            p.setPen(QPen(selected?QColor("#ffd99b"):QColor("#2c4958"),selected?1.7:.6));
            if(names){p.setBrush(selected?QColor("#c08749"):QColor("#1c676b"));p.drawPolygon(west);p.setBrush(selected?QColor("#956438"):QColor("#175052"));p.drawPolygon(east);}
            p.setBrush(selected?QColor("#ffc780"):names?QColor("#60c1ba"):QColor("#182d38"));p.drawPolygon(top);
            QPainterPath path;path.setFillRule(Qt::WindingFill);path.addPolygon(top);if(names){path.addPolygon(west);path.addPolygon(east);}hits<<Hit{path,gi,si};}
    }
    const Hit*at(QPoint point)const{for(auto i=hits.crbegin();i!=hits.crend();++i)if(i->polygon.contains(point))return &*i;return nullptr;}
    void mouseMoveEvent(QMouseEvent*e)override{auto*h=at(e->pos());if(!h){setToolTip({});unsetCursor();return;}setCursor(Qt::PointingHandCursor);auto it=data.cells.constFind(catalogCell(h->g,h->s));int n=it==data.cells.cend()?0:it.value().size();
        setToolTip(QString("%1 · %2\n%3 indexed tensor names, not bytes").arg(data.groups[h->g].label,data.shards[h->s]).arg(n));}
    void mousePressEvent(QMouseEvent*e)override{if(e->button()==Qt::LeftButton){auto*h=at(e->pos());if(h&&picked)picked(h->g,h->s);}}
private:const CatalogData&data;int group=0,shard=0;
};
}
void showCatalog(const CatalogData&c,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("WeightLab · Shard Catalog");d.setAccessibleName("Index-only shard membership catalog");auto*lay=new QVBoxLayout(&d);lay->setContentsMargins(12,9,12,9);lay->setSpacing(5);
    lay->addWidget(label("SHARD CATALOG   /   INDEX ONLY · NO WEIGHTS OPENED","eyebrow"));
    auto*title=label(QString("%1 names   ·   %2 shards   ·   %3 scoped groups").arg(QLocale().toString(c.entries.size())).arg(c.shards.size()).arg(c.groups.size()),"hero");lay->addWidget(title);
    auto*note=label(c.hasDeclared?QString("Index declares %1 total across all shards. Per-tensor shapes, sizes and values are unknown.").arg(humanBytes(c.declaredBytes)):"Per-tensor shapes, sizes and values are unknown. No shard bytes have been read.","small");note->setWordWrap(true);lay->addWidget(note);
    auto*findRow=new QHBoxLayout;auto*search=new QLineEdit;search->setAccessibleName("Exact catalog tensor name");search->setPlaceholderText("Locate exact indexed tensor name…");auto*locate=button("Locate"),*find=button("Find names…");find->setAccessibleName("Find indexed names");findRow->addWidget(search,1);findRow->addWidget(locate);findRow->addWidget(find);lay->addLayout(findRow);
    auto*row=new QHBoxLayout;auto*group=new QComboBox,*shard=new QComboBox;group->setAccessibleName("Catalog scoped group");shard->setAccessibleName("Catalog shard");for(const auto&g:c.groups)group->addItem(g.label);shard->addItems(c.shards);group->setMinimumContentsLength(10);shard->setMinimumContentsLength(12);group->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);shard->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);row->addWidget(group,1);row->addWidget(shard,2);lay->addLayout(row);
    auto*split=new QSplitter(Qt::Horizontal);auto*atlas=new CatalogAtlas(c);split->addWidget(atlas);auto*right=new QWidget;auto*panel=new QVBoxLayout(right);panel->setContentsMargins(4,1,1,1);panel->setSpacing(4);
    auto*count=label("","small");count->setAccessibleName("Selected catalog cell count");panel->addWidget(count);auto*members=new QListWidget;members->setAccessibleName("Catalog tensor names in selected cell");members->setTextElideMode(Qt::ElideLeft);members->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);panel->addWidget(members,1);
    auto*pages=new QHBoxLayout;auto*prev=button("Previous"),*next=button("Next");prev->setAccessibleName("Previous catalog name page");next->setAccessibleName("Next catalog name page");pages->addWidget(prev);pages->addWidget(next);panel->addLayout(pages);split->addWidget(right);split->setStretchFactor(0,1);split->setStretchFactor(1,1);split->setSizes({560,440});lay->addWidget(split,1);
    auto*detail=label("","small");detail->setTextFormat(Qt::PlainText);detail->setWordWrap(true);detail->setAccessibleName("Catalog selected tensor attribution");lay->addWidget(detail);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*copy=buttons->addButton("Copy membership",QDialogButtonBox::ActionRole);lay->addWidget(buttons);
    int page=0,per=48;QVector<int> current;bool changing=false;int currentIndex=-1;
    auto updateDetail=[&]{auto*item=members->currentItem();currentIndex=item?item->data(Qt::UserRole).toInt():-1;copy->setEnabled(currentIndex>=0);
        if(currentIndex<0){detail->setText("Select a listed name for its index attribution. Empty tiles contain no listed names.");return;}
        auto&e=c.entries[currentIndex];detail->setText(e.name+"\n"+c.shards[e.shard]+"   /   name-derived role: "+e.role+"   /   dtype and shape unknown");};
    auto draw=[&]{const int g=group->currentIndex(),s=shard->currentIndex();atlas->select(g,s);QSignalBlocker block(members);members->clear();
        int maxPage=qMax(0,(current.size()-1)/per);page=qBound(0,page,maxPage);for(int j=page*per;j<qMin(current.size(),(page+1)*per);++j){int id=current[j];const auto&e=c.entries[id];auto*item=new QListWidgetItem(e.name,members);item->setData(Qt::UserRole,id);item->setToolTip(e.name);}
        prev->setEnabled(page>0);next->setEnabled(page<maxPage);count->setText(QString("%1 indexed names · page %2/%3").arg(current.size()).arg(page+1).arg(maxPage+1));if(members->count())members->setCurrentRow(0);updateDetail();};
    auto change=[&]{if(changing)return;page=0;auto it=c.cells.constFind(catalogCell(group->currentIndex(),shard->currentIndex()));current=it==c.cells.cend()?QVector<int>{}:it.value();
        std::sort(current.begin(),current.end(),[&](int a,int b){return c.entries[a].name<c.entries[b].name;});draw();};
    auto choose=[&](int g,int s){changing=true;group->setCurrentIndex(g);shard->setCurrentIndex(s);changing=false;change();};atlas->picked=choose;
    QObject::connect(group,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){change();});QObject::connect(shard,QOverload<int>::of(&QComboBox::currentIndexChanged),&d,[&](int){change();});
    QObject::connect(prev,&QPushButton::clicked,&d,[&]{--page;draw();});QObject::connect(next,&QPushButton::clicked,&d,[&]{++page;draw();});QObject::connect(members,&QListWidget::currentRowChanged,&d,[&](int){updateDetail();});
    auto jump=[&]{auto it=c.byName.constFind(search->text());if(it==c.byName.cend()){members->setCurrentRow(-1);currentIndex=-1;copy->setEnabled(false);detail->setText("No exact indexed name: "+search->text());return;}int id=it.value();auto&e=c.entries[id];choose(e.group,e.shard);int j=current.indexOf(id);page=j/per;draw();members->setCurrentRow(j%per);members->scrollToItem(members->currentItem());};QObject::connect(search,&QLineEdit::returnPressed,&d,jump);QObject::connect(locate,&QPushButton::clicked,&d,jump);
    QObject::connect(find,&QPushButton::clicked,&d,[&]{int id=findCatalogName(c,group->currentIndex(),{},&d);if(id>=0){search->setText(c.entries[id].name);jump();}});
    if(c.indexHash==kimiIndexPin()) {
        auto*preflight=buttons->addButton("Kimi preflight…",QDialogButtonBox::ActionRole);preflight->setAccessibleName("Inspect pinned Kimi storage contract");
        QObject::connect(preflight,&QPushButton::clicked,&d,[&]{
            auto cfg=QFileDialog::getOpenFileName(&d,"Choose pinned Kimi config.json",{},"Kimi config (*.json)");if(cfg.isEmpty())return;
            auto raw=QFileDialog::getOpenFileName(&d,"Choose Kimi shard 02 or its raw header JSON (header only)",QFileInfo(cfg).absolutePath(),"Shard or header (*.safetensors *.json *.bin);;All files (*)");if(raw.isEmpty())return;
            QProgressDialog progress("Verifying pinned Kimi metadata…","Cancel",0,0,&d);progress.setWindowModality(Qt::WindowModal);progress.setMinimumDuration(0);progress.setAutoClose(false);progress.show();
            QEventLoop loop;std::atomic_bool canceled{false};KimiMetadata m;QString failure;
            QObject::connect(&progress,&QProgressDialog::canceled,&d,[&]{canceled.store(true);});
            std::unique_ptr<QThread> worker(QThread::create([&]{try{m=readKimiMetadata(c,cfg,raw,[&](const QString&,U64,U64){return !canceled.load();});}catch(const std::exception&e){failure=QString::fromUtf8(e.what());}}));
            QObject::connect(worker.get(),&QThread::finished,&loop,&QEventLoop::quit);worker->start();loop.exec();worker->wait();
            {QSignalBlocker quiet(&progress);progress.close();}
            if(canceled.load()||failure=="Cancelled")return;
            if(!failure.isEmpty()){QMessageBox::warning(&d,"Kimi preflight unavailable",failure);return;}
            int layer=1,expert=0;if(currentIndex>=0){const auto&e=c.entries[currentIndex];const auto&g=c.groups[e.group];if(g.scope=="Language layer"&&g.ordinal>=1&&g.ordinal<=92)layer=g.ordinal;if(e.expert>=0&&e.expert<896)expert=e.expert;}
            showKimiPreflight(c,m,layer,expert,&d);
        });
    }
    QObject::connect(copy,&QPushButton::clicked,&d,[&]{if(currentIndex<0)return;auto&e=c.entries[currentIndex];QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(QJsonObject{{"source","index only; weights not read"},{"tensor",e.name},{"shard",c.shards[e.shard]},{"scope",c.groups[e.group].label},{"nameDerivedRole",e.role},{"indexSHA256",c.indexHash}}).toJson(QJsonDocument::Indented)));});
    QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);const auto&initial=c.entries.first();choose(initial.group,initial.shard);auto*screen=QGuiApplication::primaryScreen();auto sz=screen?screen->availableGeometry().size():QSize(1100,720);d.resize(qMin(1000,sz.width()-32),qMin(650,sz.height()-60));d.exec();
}
void MainWindow::chooseCatalog(){auto path=QFileDialog::getOpenFileName(this,"Open index catalog without weights",{},"SafeTensors index (*.json)");if(path.isEmpty())return;auto c=std::make_shared<CatalogData>();runJob("Opening local index only…",[=](const Progress&p){*c=readCatalog(path,p);},[=](const QString&e){if(!e.isEmpty()){fail(e,false);return;}showCatalog(*c,this);});}

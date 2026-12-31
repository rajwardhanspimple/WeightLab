namespace {
class FinderText final: public QLineEdit{
public:std::function<void(int)>step;std::function<void()>pick;
protected:void keyPressEvent(QKeyEvent*e)override{if(e->modifiers()==Qt::NoModifier){if(e->key()==Qt::Key_Down||e->key()==Qt::Key_Up){if(step)step(e->key()==Qt::Key_Down?1:-1);e->accept();return;}if(e->key()==Qt::Key_Return||e->key()==Qt::Key_Enter){if(pick)pick();e->accept();return;}}QLineEdit::keyPressEvent(e);}
};
int findCatalogName(const CatalogData&c,int initialGroup,const QString&initial,QWidget*parent){
    QDialog dialog(parent);dialog.setWindowTitle("WeightLab · Find indexed names");dialog.setAccessibleName("Find indexed tensor names");auto*layout=new QVBoxLayout(&dialog);layout->setContentsMargins(13,10,13,10);
    layout->addWidget(label("INDEXED NAMES   /   FINDER","eyebrow"));auto*mode=new QComboBox;mode->setAccessibleName("Catalog search mode");mode->addItem("Words anywhere in a scoped group");mode->addItem("Exact-case prefix across all names");layout->addWidget(mode);
    auto*groups=new QComboBox;groups->setAccessibleName("Finder search group");for(const auto&g:c.groups)groups->addItem(g.label);groups->setCurrentIndex(qBound(0,initialGroup,c.groups.size()-1));layout->addWidget(groups);
    auto*query=new FinderText;query->setAccessibleName("Catalog search text");query->setMaxLength(1024);query->setPlaceholderText("Examples: experts.894. w3 scale · or a full-name prefix");query->setText(initial);layout->addWidget(query);
    auto*status=label("","small");status->setAccessibleName("Catalog match count");layout->addWidget(status);auto*list=new QListWidget;list->setAccessibleName("Catalog finder matches");list->setTextElideMode(Qt::ElideLeft);layout->addWidget(list,1);
    auto*of=label("","small");of->setTextFormat(Qt::PlainText);of->setWordWrap(true);of->setAccessibleName("Finder exact attribution");layout->addWidget(of);
    auto*controls=new QHBoxLayout;auto*prev=button("Previous"),*next=button("Next");prev->setAccessibleName("Previous finder page");next->setAccessibleName("Next finder page");controls->addWidget(prev);controls->addWidget(next);auto*go=button("Show in atlas");go->setAccessibleName("Show matched name in atlas");controls->addWidget(go,1);auto*cancel=button("Cancel");controls->addWidget(cancel);layout->addLayout(controls);
    QVector<int>found;QStringList words;QPair<int,int>range{0,0};int page=0,scan=0,result=-1;bool running=false;constexpr int stride=32;QTimer timer(&dialog);timer.setInterval(0);
    auto prefix=[&]{return mode->currentIndex()==1;};auto count=[&]{return prefix()?range.second-range.first:found.size();};auto at=[&](int n){return prefix()?c.lexical[range.first+n]:found[n];};
    auto inspect=[&]{auto*item=list->currentItem();go->setEnabled(!running&&item);if(!item){of->setText("No name selected.");return;}const auto&e=c.entries[item->data(Qt::UserRole).toInt()];of->setText(e.name+"\n"+c.shards[e.shard]);};
    auto draw=[&]{QSignalBlocker block(list);list->clear();int n=count(),pages=qMax(1,(n+stride-1)/stride);page=qBound(0,page,pages-1);
        for(int k=page*stride;k<qMin(n,(page+1)*stride);++k){int id=at(k);auto&i=c.entries[id];auto*item=new QListWidgetItem(i.name,list);item->setData(Qt::UserRole,id);item->setToolTip(i.name+"\n"+c.shards[i.shard]);}if(list->count())list->setCurrentRow(0);
        status->setText(QString("%1 matching names  ·  page %2/%3  ·  %4").arg(QLocale().toString(n)).arg(page+1).arg(pages).arg(prefix()?"whole index, case-sensitive prefix":groups->currentText()+", all words"));prev->setEnabled(page>0);next->setEnabled(page+1<pages);inspect();};
    auto restart=[&]{timer.stop();running=false;page=0;scan=0;found.clear();groups->setEnabled(!prefix());
        if(prefix()){range=catalogPrefix(c,query->text());draw();return;}words=query->text().simplified().split(' ',Qt::SkipEmptyParts);
        running=true;list->clear();prev->setEnabled(false);next->setEnabled(false);go->setEnabled(false);of->setText("Searching stored names only.");status->setText("Searching "+groups->currentText()+"…");timer.start();};
    QObject::connect(&timer,&QTimer::timeout,&dialog,[&]{const auto&ids=c.perGroup[groups->currentIndex()];int end=qMin(scan+1536,ids.size());for(;scan<end;++scan){const auto id=ids[scan];bool ok=true;for(const auto&w:words)if(!c.entries[id].name.contains(w,Qt::CaseInsensitive)){ok=false;break;}if(ok)found<<id;}
        if(scan==ids.size()){timer.stop();running=false;draw();}});
    auto choose=[&]{if(!running&&go->isEnabled()&&list->currentItem()){result=list->currentItem()->data(Qt::UserRole).toInt();dialog.accept();}};
    query->step=[&](int delta){if(list->count())list->setCurrentRow(qBound(0,list->currentRow()+delta,list->count()-1));};query->pick=choose;
    QObject::connect(query,&QLineEdit::textChanged,&dialog,[&]{restart();});QObject::connect(mode,QOverload<int>::of(&QComboBox::currentIndexChanged),&dialog,[&](int){restart();});QObject::connect(groups,QOverload<int>::of(&QComboBox::currentIndexChanged),&dialog,[&](int){restart();});
    QObject::connect(prev,&QPushButton::clicked,&dialog,[&]{--page;draw();});QObject::connect(next,&QPushButton::clicked,&dialog,[&]{++page;draw();});QObject::connect(list,&QListWidget::currentRowChanged,&dialog,[&](int){inspect();});QObject::connect(list,&QListWidget::itemActivated,&dialog,[&]{choose();});QObject::connect(go,&QPushButton::clicked,&dialog,choose);QObject::connect(cancel,&QPushButton::clicked,&dialog,&QDialog::reject);
    restart();query->setFocus();auto*s=QGuiApplication::primaryScreen();auto size=s?s->availableGeometry().size():QSize(900,650);dialog.resize(qMin(850,size.width()-30),qMin(520,size.height()-58));dialog.exec();timer.stop();return result;
}
}

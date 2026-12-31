// Open only documented text stored beside the native package. Do not follow external
// links, fetch images, run examples, or resolve paths outside the selected docs root.
class PlainOfflinePage final:public QTextBrowser{
protected:QVariant loadResource(int,const QUrl&)override{return {};}
};
QString offlineGuideRoot(){
    QDir bin(QCoreApplication::applicationDirPath());
    for(const auto&p:QStringList{bin.filePath("docs"),bin.filePath("../share/weightlab-studio/docs"),bin.filePath("../docs")}){
        QFileInfo dir(p);if(!dir.isDir()||dir.isSymLink())continue;QDir d(dir.canonicalFilePath());
        if(d.exists("COMMANDS.md")&&d.exists("RUN-LEDGER.md"))return d.absolutePath();
    }return {};
}
bool validGuideLeaf(const QString&f){static const QRegularExpression re("^(?:[A-Z0-9-]+\\.md|QA-[A-Z0-9-]+\\.json)$");return re.match(f).hasMatch();}
bool readOfflineGuide(const QString&root,const QString&leaf,QByteArray&bytes){
    if(root.isEmpty()||!validGuideLeaf(leaf))return false;
    QFileInfo f(QDir(root).filePath(leaf));
    if(!f.isFile()||f.isSymLink()||f.size()<1||f.size()>512*1024||f.canonicalPath()!=QFileInfo(root).canonicalFilePath())return false;
    QFile file(f.absoluteFilePath());if(!file.open(QIODevice::ReadOnly))return false;bytes=file.read(512*1024+1);return bytes.size()==f.size();
}
void showOfflinePage(const QString&root,const QString&initial,QWidget*parent){
    QDialog d(parent);d.setWindowTitle("WeightLab · Packaged guide");d.setAccessibleName("Packaged local guide");
    auto*v=new QVBoxLayout(&d);v->setContentsMargins(10,7,10,7);v->setSpacing(4);auto*where=label({},"eyebrow");where->setAccessibleName("Open packaged guide");v->addWidget(where);
    auto*view=new PlainOfflinePage;view->setAccessibleName("Local guide body");view->setOpenLinks(false);view->setOpenExternalLinks(false);v->addWidget(view,1);
    QPalette colors=view->palette();colors.setColor(QPalette::Base,QColor("#0c121e"));colors.setColor(QPalette::Text,QColor("#e2eaf6"));colors.setColor(QPalette::Link,QColor("#70e7d3"));colors.setColor(QPalette::LinkVisited,QColor("#bcafff"));view->setPalette(colors);
    auto*status=label("Bundled text · examples are not executed","small");status->setWordWrap(true);v->addWidget(status);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Close);auto*back=buttons->addButton("Back",QDialogButtonBox::ActionRole);v->addWidget(buttons);QStringList history;
    auto render=[&](const QString&leaf,bool push){QByteArray data;if(!readOfflineGuide(root,leaf,data)){status->setText("That reference is not available in this offline package.");return false;}if(push)history<<leaf;where->setText("OFFLINE GUIDE   /   "+leaf);auto*doc=new QTextDocument(view);doc->setDefaultFont(view->font());
        if(leaf.endsWith(".md"))doc->setMarkdown(QString::fromUtf8(data));else doc->setPlainText(QString::fromUtf8(data));
        // A QLabel/QTextEdit stylesheet alone does not replace Qt Markdown's literal
        // blue anchor char format. Never let the previous click style a new JSON page.
        struct Span{int start,size;bool link;};QVector<Span> spans;
        for(auto b=doc->begin();b!=doc->end();b=b.next())for(auto it=b.begin();!it.atEnd();++it){auto frag=it.fragment();if(frag.isValid())spans<<Span{frag.position(),frag.length(),frag.charFormat().isAnchor()&&!frag.charFormat().anchorHref().isEmpty()};}
        for(auto piece:spans){QTextCursor cursor(doc);cursor.setPosition(piece.start);cursor.setPosition(piece.start+piece.size,QTextCursor::KeepAnchor);QTextCharFormat style;style.setForeground(QColor(piece.link?"#70e7d3":"#e2eaf6"));if(piece.link)style.setFontUnderline(true);cursor.mergeCharFormat(style);}
        view->setDocument(doc);view->verticalScrollBar()->setValue(0);back->setEnabled(history.size()>1);status->setText("Bundled text · examples are not executed");return true;};
    QObject::connect(view,&QTextBrowser::anchorClicked,&d,[&](const QUrl&u){if(!u.isRelative()||u.hasQuery()){status->setText("External reference not opened. This reader stays offline.");return;}
        if(u.path().isEmpty()&&u.hasFragment()){view->scrollToAnchor(u.fragment());return;}if(render(u.path(),true)&&u.hasFragment())view->scrollToAnchor(u.fragment());});
    QObject::connect(back,&QPushButton::clicked,&d,[&]{if(history.size()>1){history.removeLast();render(history.last(),false);}});QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);
    if(!render(initial,true))return;
    d.resize(parent->size());d.exec();
}

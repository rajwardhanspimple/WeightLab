// Optional private-input acceptance: operate the native pickers, review, save and receipt.
//   assess ARCH WIDTH EXPECTED_JSON EMPTY_DIR   |   stage ARCH TARGET BIND SLOT EXPECTED_OUTPUT EMPTY_DIR
#include "studio.hpp"
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QInputDialog>
#include <QtWidgets/QMessageBox>
#include <QtGui/QScreen>
#include <QtGui/QClipboard>
#include <cstdio>
using namespace wl;
static QByteArray read(const QString&p){QFile f(p);if(!f.open(QIODevice::ReadOnly))return {};return f.readAll();}
static bool save(const QString&p,const QByteArray&b){QFile f(p);return f.open(QIODevice::WriteOnly|QIODevice::NewOnly)&&f.write(b)==b.size();}
int main(int argc,char**argv){
    QApplication a(argc,argv);a.setAttribute(Qt::AA_DontUseNativeDialogs);installTheme(a);auto x=a.arguments();
    if(x.size()<2)return 2;
    bool assess=x[1]=="assess";if((assess&&x.size()!=6)||(!assess&&(x[1]!="stage"||x.size()!=8)))return 2;
    QDir out(x.last());if(!out.exists()||!out.entryList(QDir::Files).isEmpty())return 3;const QString newFile=out.absoluteFilePath("checkpoint.safetensors");
    MainWindow w;w.resize(884,460);w.show();if(!w.openModel(assess?x[2]:x[3],false)||(!assess&&!w.openBinding(x[4],false)))return 4;
    const int original=w.selectedTensor();QPushButton*open=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Open Studio actions")open=b;if(!open)return 5;
    const auto expected=assess?QJsonDocument::fromJson(read(x[4])).object():QJsonObject();
    const int value=(assess?x[3]:x[5]).toInt();if(assess&&expected["requestedWidth"]!=value)return 6;
    auto inBounds=[&](QDialog*d,QWidget*b){auto e=a.primaryScreen()->availableGeometry().size();return b&&b->isVisible()&&b->isEnabled()&&d->width()<=e.width()&&d->height()<=e.height()&&d->rect().contains(QRect(b->mapTo(d,QPoint()),b->size()));};
    auto setFile=[&](QDialog*d,const QString&path,bool exists){auto*f=qobject_cast<QFileDialog*>(d);if(!f)return false;auto fi=QFileInfo(path);f->setDirectory(fi.absolutePath());auto*edit=f->findChild<QLineEdit*>("fileNameEdit");if(!edit)return false;edit->setText(fi.fileName());auto selected=QFileInfo(f->selectedFiles().value(0));if(selected.absoluteFilePath()!=fi.absoluteFilePath()||fi.exists()!=exists)return false;QMetaObject::invokeMethod(f,"accept",Qt::QueuedConnection);return true;};
    int step=0;QElapsedTimer clock;clock.start();QTimer tick;tick.setInterval(40);QObject::connect(&tick,&QTimer::timeout,[&]{
        auto fail=[&](int n){std::fprintf(stderr,"Native witness refused at step %d (%d)\n",step,n);a.exit(n);};
        if(clock.elapsed()>165000){fail(17);return;}auto*d=qobject_cast<QDialog*>(a.activeModalWidget());
        if(!d){if(step==8){bool ok=w.selectedTensor()==original;if(!assess){auto raw=a.clipboard()->text().toUtf8();auto b=QJsonDocument::fromJson(raw).object(),prior=QJsonDocument::fromJson(read(x[4])).object();auto file=read(newFile);prior["sha256"]=QString::fromLatin1(QCryptographicHash::hash(file,QCryptographicHash::Sha256).toHex());ok=ok&&!file.isEmpty()&&file==read(x[6])&&b==prior&&save(out.filePath("binding.json"),raw);}a.exit(ok?0:20);}return;}
        if(!step&&d->accessibleName()=="Search Studio actions"){auto*q=d->findChild<QLineEdit*>();q->setText(assess?"Check exact channel contraction":"Compare incoming expert");step=1;QKeyEvent ev(QEvent::KeyPress,Qt::Key_Return,Qt::NoModifier);a.sendEvent(q,&ev);return;}
        if(!assess&&step==1&&qobject_cast<QFileDialog*>(d)){step=2;if(!setFile(d,x[2],true))fail(7);return;}
        if(step==(assess?1:2)&&qobject_cast<QInputDialog*>(d)){auto*spin=static_cast<QInputDialog*>(d);spin->setIntValue(value);step=3;QMetaObject::invokeMethod(d,"accept",Qt::QueuedConnection);return;}
        if(assess&&step==3&&d->accessibleName()=="Exact channel contraction assessment"){
            QPushButton*b=nullptr;QLabel*title=nullptr;QTableWidget*table=nullptr;for(auto*p:d->findChildren<QPushButton*>())if(p->text()=="Copy assessment")b=p;for(auto*p:d->findChildren<QLabel*>())if(p->accessibleName()=="Exact contraction verdict")title=p;for(auto*p:d->findChildren<QTableWidget*>())if(p->accessibleName()=="Provable channel groups")table=p;
            if(!inBounds(d,b)||!title||!table||title->text()!=(expected["planFound"].toBool()?"Exact channel map found":"No exact map found")){fail(8);return;}
            auto rows=expected["foldedPairs"].toArray();if(table->rowCount()!=rows.size()+expected["omittedInert"].toArray().size()){fail(9);return;}for(int i=0;i<rows.size();++i){auto r=rows[i].toObject();if(table->item(i,0)->text()!=QString("%1 + %2").arg(r["retainedSource"].toInt()).arg(r["mergedSource"].toInt())){fail(10);return;}}
            b->click();auto bytes=a.clipboard()->text().toUtf8();if(QJsonDocument::fromJson(bytes).object()!=expected||!save(out.filePath("assessment.json"),bytes)||!d->grab().save(out.filePath("assessment.png"))){fail(11);return;}step=8;d->reject();return;}
        if(!assess&&step==3&&d->accessibleName()=="Expert transfer review"){
            auto*b=d->findChild<QPushButton*>("stageTransfer");QPushButton*copy=nullptr;for(auto*p:d->findChildren<QPushButton*>())if(p->text()=="Copy plan JSON")copy=p;if(!inBounds(d,b)||!inBounds(d,copy)){fail(12);return;}copy->click();auto raw=a.clipboard()->text().toUtf8();auto plan=QJsonDocument::fromJson(raw).object();if(plan["intermediateMapping"].toObject()["foldedPairs"].toArray().size()!=1||!save(out.filePath("plan.json"),raw)||!d->grab().save(out.filePath("review.png"))){fail(13);return;}
            std::printf("Review %dx%d, stage bottom %d\n",d->width(),d->height(),QRect(b->mapTo(d,QPoint()),b->size()).bottom());step=4;QTimer::singleShot(0,b,&QAbstractButton::click);return;}
        if(!assess&&step==4&&qobject_cast<QFileDialog*>(d)){step=5;if(!setFile(d,newFile,false))fail(14);return;}
        if(!assess&&step==5&&d->windowTitle()=="Checkpoint copy verified"){auto*q=qobject_cast<QMessageBox*>(d);if(!q){fail(15);return;}for(auto*b:q->buttons())if(b->text()=="Copy updated binding JSON"){step=8;QTimer::singleShot(0,b,&QAbstractButton::click);return;}fail(16);}
    });tick.start();QTimer::singleShot(0,open,&QAbstractButton::click);return a.exec();
}

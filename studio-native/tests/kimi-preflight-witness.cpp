// Private, optional: authentic catalog → config/header choosers → preflight → reference
// chooser → select real late slot/table row → clipboard → return to preserved catalog.
#include "studio.hpp"
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QHeaderView>
#include <QtGui/QClipboard>
#include <QtGui/QScreen>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QApplication app(argc,argv);app.setAttribute(Qt::AA_DontUseNativeDialogs);installTheme(app);auto a=app.arguments();if(a.size()!=6)return 2;QDir proof(a[5]);if(!proof.exists()||proof.exists("selected.json"))return 2;auto c=readCatalog(a[1]);QWidget parent;parent.resize(884,460);parent.show();
int st=0,err=0;bool sawLate=false;QTimer poll;poll.setInterval(40);QElapsedTimer et;et.start();
auto fail=[&](int n){err=n;poll.stop();QApplication::closeAllWindows();};
auto press=[&](QDialog*d,QString name){for(auto*b:d->findChildren<QPushButton*>())if(b->text()==name||b->accessibleName()==name){QTimer::singleShot(0,b,&QAbstractButton::click);return true;}return false;};
auto choose=[&](QFileDialog*f,const QString&path){auto fi=QFileInfo(path);f->setDirectory(fi.absolutePath());auto*edit=f->findChild<QLineEdit*>("fileNameEdit");if(!edit)return false;edit->setText(fi.fileName());if(QFileInfo(f->selectedFiles().value(0)).canonicalFilePath()!=fi.canonicalFilePath())return false;QMetaObject::invokeMethod(f,"accept",Qt::QueuedConnection);return true;};
QObject::connect(&poll,&QTimer::timeout,[&]{if(et.elapsed()>100000){fail(16);return;}auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;
if(!st&&d->accessibleName()=="Index-only shard membership catalog"){st=1;if(!press(d,"Inspect pinned Kimi storage contract"))fail(3);return;}
if(auto*f=qobject_cast<QFileDialog*>(d)){if(st==1){st=2;if(!choose(f,a[2]))fail(4);}else if(st==2){st=3;if(!choose(f,a[3]))fail(5);}else if(st==4){st=5;if(!choose(f,a[4]))fail(6);}return;}
if(st==11&&d->accessibleName()=="Index-only shard membership catalog"){st=12;poll.stop();d->reject();return;}
if(d->accessibleName()!="Kimi expert compatibility preflight")return;
QSpinBox*l=nullptr,*e=nullptr;for(auto*x:d->findChildren<QSpinBox*>()){if(x->accessibleName()=="Kimi routed layer")l=x;else if(x->accessibleName()=="Kimi expert slot")e=x;}auto*table=d->findChild<QTableWidget*>();QPushButton*copy=nullptr;for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy evidence")copy=b;
if(!l||!e||!table||!copy){fail(7);return;}
auto current=[&]{copy->click();return QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object();};
if(st==3){e->setValue(895);l->setValue(92);auto r=current();sawLate=r["expert"]==895&&r["layer"]==92&&r["descriptorCount"]==0&&r["roles"].toArray()[10].toObject()["dtype"].isNull()&&r["knownExpertStorageBytes"].isNull();
    if(!sawLate||!d->grab().save(proof.filePath("index-only.png"))){fail(8);return;}l->setValue(1);st=4;if(!press(d,"Compare .moex…"))fail(9);return;}
if(st!=5)return;
auto r=current();if(!r["comparison"].toObject()["referenceLoaded"].toBool())return;
table->setCurrentCell(10,0);table->scrollToItem(table->item(10,0));auto*detail=static_cast<QLabel*>(nullptr);for(auto*x:d->findChildren<QLabel*>())if(x->accessibleName()=="Selected Kimi storage interval")detail=x;
QJsonObject role=r["roles"].toArray()[10].toObject();bool ok=sawLate&&r["descriptorCount"]==11&&r["knownExpertStorageBytes"]=="17547264"&&!r["comparison"].toObject()["canStage"].toBool()&&r["comparison"].toObject()["referenceHidden"]==1024&&detail&&detail->text().contains(role["tensor"].toString())&&detail->text().contains(role["absoluteStart"].toString())&&d->rect().contains(QRect(copy->mapTo(d,QPoint()),copy->size()))&&d->width()<=app.primaryScreen()->availableGeometry().width()&&d->height()<=app.primaryScreen()->availableGeometry().height();
QFile file(proof.filePath("selected.json"));if(!ok||!file.open(QIODevice::WriteOnly|QIODevice::NewOnly)||file.write(QJsonDocument(r).toJson())<1000||!d->grab().save(proof.filePath("selected.png"))){fail(10);return;}
std::cout<<"Actual catalog/config/header/verified reference chooser, late unknown and full L1 E895 evidence/copy; dialog "<<d->width()<<"x"<<d->height()<<" logical.\n";st=11;d->reject();
});poll.start();showCatalog(c,&parent);return err?err:st==12?0:15;}

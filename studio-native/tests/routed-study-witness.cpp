// Optional real native flow; requires original local assets. No checkpoint writes.
#include "studio.hpp"
#include <QtWidgets/QComboBox>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QDialogButtonBox>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QMessageBox>
#include <QtGui/QClipboard>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QApplication app(argc,argv);app.setAttribute(Qt::AA_DontUseNativeDialogs);installTheme(app);const auto a=app.arguments();if(a.size()!=5)return 2;QDir out(a[4]);if(!out.exists()||out.exists("gui-results.json")||out.exists("response.png"))return 2;MainWindow w;w.show();w.resize(1092,550);if(!w.openModel(a[1],false))return 3;
    auto*direct=static_cast<QPushButton*>(nullptr);for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Compare pinned Granite routed responses")direct=b;if(!direct||!direct->isVisible())return 4;int phase=0;bool ok=false;QElapsedTimer t;t.start();QTimer timer;timer.setInterval(40);
    QObject::connect(&timer,&QTimer::timeout,&app,[&]{if(t.elapsed()>160000){std::cerr<<"Timed out, phase "<<phase<<" "<<w.lastError().toStdString()<<"\n";app.exit(9);return;}auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;static QString state;const QString now=QString::number(phase)+":"+d->windowTitle();if(now!=state){std::cerr<<now.toStdString()<<"\n";state=now;}
        if((phase==0||phase==2)&&qobject_cast<QFileDialog*>(d)){auto*f=static_cast<QFileDialog*>(d);const bool donor=phase==0;phase=donor?1:3;const QFileInfo file(donor?a[2]:a[3]);const auto expected=file.canonicalFilePath();f->setDirectory(file.absolutePath());auto*entry=f->findChild<QLineEdit*>("fileNameEdit");if(!entry||expected.isEmpty()){app.exit(11);return;}entry->setText(file.fileName());if(QFileInfo(f->selectedFiles().value(0)).canonicalFilePath()!=expected){std::cerr<<"Incorrect selection "<<f->selectedFiles().join(" ").toStdString()<<"\n";app.exit(12);return;}QMetaObject::invokeMethod(f,"accept",Qt::QueuedConnection);return;}
        if(phase==1){auto*q=qobject_cast<QMessageBox*>(d);if(!q)return;for(auto*b:q->buttons())if(b->text()=="Load local vectors…"){phase=2;b->click();return;}return;}
        if(phase==3&&d->accessibleName()=="Routed response comparison"){phase=4;d->resize(720,440);app.processEvents();QComboBox*v=nullptr,*cond=nullptr;for(auto*c:d->findChildren<QComboBox*>()){if(c->accessibleName()=="Routed diagnostic vector")v=c;if(c->accessibleName()=="Diagnostic expert condition")cond=c;}auto*coord=d->findChild<QSpinBox*>();QPushButton*copy=nullptr;for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy study JSON")copy=b;if(v&&cond&&coord&&copy&&v->count()>=2){v->setCurrentIndex(1);cond->setCurrentIndex(1);coord->setValue(911);app.processEvents();copy->click();auto raw=app.clipboard()->text().toUtf8();auto j=QJsonDocument::fromJson(raw).object();QFile f(out.filePath("gui-results.json"));ok=j["probes"].toArray().size()==v->count()&&j["inputFileSHA256"].isString()&&f.open(QIODevice::NewOnly|QIODevice::WriteOnly)&&f.write(raw)==raw.size()&&d->grab().save(out.filePath("response.png"));}d->reject();QTimer::singleShot(0,&app,[&]{app.exit(ok?0:5);});}
    });timer.start();QTimer::singleShot(0,&app,[&]{direct->click();});return app.exec();}

// Optional real-input UI proof. Acts on local, already materialized archives only.
// SOURCE.moex RECEIVER.moex VECTORS.json NEW_RECEIPT.json
#include "studio.hpp"
#include <QtGui/QClipboard>
#include <QtGui/QScreen>
#include <QtWidgets/QDialogButtonBox>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QComboBox>
#include <QtWidgets/QSpinBox>
#include <cstdio>
using namespace wl;
int main(int argc,char**argv){QApplication app(argc,argv);app.setAttribute(Qt::AA_DontUseNativeDialogs);installTheme(app);auto args=app.arguments();if(args.size()!=5||QFileInfo::exists(args[4]))return 2;
 MainWindow w;w.resize(884,460);w.show();if(!w.openModel(args[1],false)||!w.model()->canProbe())return 3;const int selected=w.selectedTensor();
 int step=0;QElapsedTimer time;time.start();QTimer poll;poll.setInterval(65);QObject::connect(&poll,&QTimer::timeout,[&]{auto err=[&](int c){std::fprintf(stderr,"projection witness step %d error %d\n",step,c);app.exit(c);};if(time.elapsed()>150000){err(20);return;}
 auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d){if(step==6){if(w.selectedTensor()!=selected){err(11);return;}app.exit(0);}return;}
 if(step==0&&d->accessibleName()=="Search Studio actions"){auto*e=d->findChild<QLineEdit*>();if(!e){err(4);return;}e->setFocus();e->setText("cross-width coordinate projections");QKeyEvent enter(QEvent::KeyPress,Qt::Key_Return,Qt::NoModifier);step=1;QApplication::sendEvent(e,&enter);return;}
 if((step==1||step==3)&&qobject_cast<QFileDialog*>(d)){auto*f=static_cast<QFileDialog*>(d);auto path=QFileInfo(args[step==1?2:3]);f->setDirectory(path.absolutePath());auto*e=f->findChild<QLineEdit*>("fileNameEdit");if(!e){err(5);return;}e->setText(path.fileName());if(QFileInfo(f->selectedFiles().value(0)).absoluteFilePath()!=path.absoluteFilePath()){err(6);return;}++step;QMetaObject::invokeMethod(f,"accept",Qt::QueuedConnection);return;}
 if(step==2&&d->accessibleName()=="Set up coordinate projection"){auto*c=d->findChild<QComboBox*>();auto*b=d->findChild<QDialogButtonBox*>();if(!c||!b){err(7);return;}c->setCurrentIndex(1);++step;QTimer::singleShot(0,b->button(QDialogButtonBox::Ok),&QPushButton::click);return;}
 if(step==4&&d->accessibleName()=="Coordinate projection bench"){auto bound=app.primaryScreen()->availableGeometry().size();if(d->width()>bound.width()||d->height()>bound.height()){err(9);return;}QComboBox*side=nullptr,*vec=nullptr;QSpinBox*axis=nullptr;QWidget*chart=nullptr;QLabel*value=nullptr;QPushButton*copy=nullptr;
 for(auto*c:d->findChildren<QComboBox*>()){if(c->accessibleName()=="Source hidden coordinate bank")side=c;else if(c->accessibleName()=="Projection input vector")vec=c;}
 for(auto*c:d->findChildren<QSpinBox*>())if(c->accessibleName()=="Projected receiver coordinate")axis=c;
 for(auto*c:d->findChildren<QWidget*>())if(c->accessibleName()=="Declared coordinate map and shared-scale outputs")chart=c;
 for(auto*c:d->findChildren<QLabel*>())if(c->accessibleName()=="Measured receiver and mapped outputs")value=c;
 for(auto*c:d->findChildren<QPushButton*>())if(c->text()=="Copy receipt JSON")copy=c;
 if(!side||!vec||!axis||!chart||!value||!copy||vec->count()<3){err(8);return;}vec->setCurrentIndex(2);side->setFocus();QKeyEvent k(QEvent::KeyPress,Qt::Key_Down,Qt::NoModifier);QApplication::sendEvent(side,&k);axis->setValue(axis->maximum());app.processEvents();
 if(!chart->accessibleDescription().contains("2047")||!value->text().contains("Source 2047")||!d->rect().contains(QRect(copy->mapTo(d,{}),copy->size()))){err(10);return;}copy->click();auto bytes=app.clipboard()->text().toUtf8();auto json=QJsonDocument::fromJson(bytes).object();QFile out(args[4]);if(json["source"].toObject()["hidden"]!=2048||json["receiver"].toObject()["hidden"]!=1024||json["training"]!=false||json["maps"].toArray().size()!=4||!out.open(QIODevice::NewOnly|QIODevice::WriteOnly)||out.write(bytes)!=bytes.size()||!d->grab().save(args[4]+".png")){err(12);return;}step=6;QTimer::singleShot(0,d,&QDialog::accept);}
 });poll.start();QTimer::singleShot(240,[&]{w.activateWindow();w.setFocus();QKeyEvent key(QEvent::KeyPress,Qt::Key_K,Qt::ControlModifier);QApplication::sendEvent(&w,&key);});return app.exec();}

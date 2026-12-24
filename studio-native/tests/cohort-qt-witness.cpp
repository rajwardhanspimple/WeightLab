// Actual on-device app entry path, local public inputs only. No mock cohort results.
// BASE_INDEX OLMOE_ARCHIVE MANIFEST NEW_PRIVATE_OUT_DIRECTORY [cancel]
#include "studio.hpp"
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QMessageBox>
#include <QtWidgets/QProgressDialog>
#include <QtWidgets/QComboBox>
#include <QtGui/QClipboard>
#include <cstdio>
using namespace wl;
int main(int argc,char**argv){QApplication app(argc,argv);app.setAttribute(Qt::AA_DontUseNativeDialogs);installTheme(app);auto a=app.arguments();if(a.size()!=5&&a.size()!=6)return 2;bool cancel=a.size()==6&&a.last()=="cancel";QDir out(a[4]);if(!out.exists()||out.exists("receipt.json"))return 2;MainWindow win;win.resize(884,460);win.show();if(!win.openModel(a[1],false))return 3;int selected=win.selectedTensor(),step=0;QElapsedTimer timer;timer.start();QTimer poll;poll.setInterval(100);
 QObject::connect(&poll,&QTimer::timeout,[&](){auto err=[&](int code){std::fprintf(stderr,"cohort witness state %d failure %d\n",step,code);app.exit(code);};if(timer.elapsed()>3600000){err(20);return;}auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d){if(step==8){if(win.selectedTensor()!=selected){err(12);return;}app.exit(0);}return;}
 if(step==0&&d->accessibleName()=="Search Studio actions"){auto*q=d->findChild<QLineEdit*>();q->setText("Score preregistered article openings");step=1;QKeyEvent k(QEvent::KeyPress,Qt::Key_Return,Qt::NoModifier);app.sendEvent(q,&k);return;}
 if(step==1&&qobject_cast<QFileDialog*>(d)){auto*q=static_cast<QFileDialog*>(d);bool input=q->windowTitle().contains("manifest");QFileInfo info(input?a[3]:a[2]);q->setDirectory(info.absolutePath());q->findChild<QLineEdit*>("fileNameEdit")->setText(info.fileName());if(!input)step=2;QMetaObject::invokeMethod(q,"accept",Qt::QueuedConnection);return;}
 if(step==2&&d->accessibleName()=="Confirm preregistered article cohort"){auto*q=qobject_cast<QMessageBox*>(d);for(auto*b:q->buttons())if(b->text()=="Run all 24"){step=3;QTimer::singleShot(0,b,&QAbstractButton::click);return;}err(4);return;}
 if(step==3&&cancel){auto*q=qobject_cast<QProgressDialog*>(d);if(q&&q->labelText().contains("Articles 1–4")&&q->value()>0){for(auto*b:q->findChildren<QPushButton*>())if(b->text()=="Cancel"){step=8;QTimer::singleShot(0,b,&QPushButton::click);return;}}return;}
 if(step==3&&d->accessibleName()=="Paired article cohort results"){auto*sel=d->findChild<QComboBox*>();if(!sel||sel->count()!=24){err(5);return;}sel->setFocus();QKeyEvent end(QEvent::KeyPress,Qt::Key_End,Qt::NoModifier);app.sendEvent(sel,&end);if(sel->currentIndex()!=23||!d->grab().save(out.filePath("cohort.png"))){err(6);return;}for(auto*b:d->findChildren<QPushButton*>())if(b->accessibleName()=="Inspect selected article targets and routes"){step=4;QTimer::singleShot(0,b,&QPushButton::click);return;}err(7);return;}
 if(step==4&&d->accessibleName()=="Foreign coordinate token trial"){for(auto*b:d->findChildren<QComboBox*>())if(b->accessibleName()=="Foreign trial target"){if(b->count()!=3){err(8);return;}b->setCurrentIndex(2);}for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="3D routes"){step=5;QTimer::singleShot(0,b,&QPushButton::click);return;}err(9);return;}
 if(step==5&&d->accessibleName()=="Measured token route field"){if(!d->grab().save(out.filePath("article48-routes.png"))){err(10);return;}step=6;d->accept();return;}
 if(step==6&&d->accessibleName()=="Foreign coordinate token trial"){step=7;d->accept();return;}
 if(step==7&&d->accessibleName()=="Paired article cohort results"){for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy full JSON"){if(!d->rect().contains(QRect(b->mapTo(d,{}),b->size()))){err(11);return;}b->click();auto bytes=app.clipboard()->text().toUtf8();auto j=QJsonDocument::fromJson(bytes).object();QFile f(out.filePath("receipt.json"));if(j["articleCount"]!=24||j["targetCount"]!=72||!f.open(QIODevice::WriteOnly|QIODevice::NewOnly)||f.write(bytes)!=bytes.size()){err(13);return;}step=8;d->accept();return;}err(14);}
 });poll.start();QTimer::singleShot(240,[&]{win.activateWindow();win.setFocus();QKeyEvent key(QEvent::KeyPress,Qt::Key_K,Qt::ControlModifier);app.sendEvent(&win,&key);});return app.exec();}

// Optional actual private publisher UI input. Does not automate any remote service.
// SHARD LAYER SLOT NEW_PRIVATE_OUTPUT.moex RECEIPT.json [cancel]
#include "studio.hpp"
#include <QtGui/QClipboard>
#include <QtGui/QScreen>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QComboBox>
#include <QtWidgets/QProgressDialog>
#include <QtWidgets/QMessageBox>
#include <cstdio>
using namespace wl;
int main(int argc,char**argv){
 QApplication app(argc,argv);app.setAttribute(Qt::AA_DontUseNativeDialogs);installTheme(app);auto a=app.arguments();if(a.size()!=6&&a.size()!=7)return 2;bool cancel=a.size()==7&&a[6]=="cancel";
 auto dest=QFileInfo(a[4]).absoluteFilePath();if(QFileInfo::exists(dest)||QFileInfo::exists(a[5]))return 2;const int layer=a[2].toInt(),slot=a[3].toInt();
 MainWindow w;w.resize(884,460);w.show();if(!w.openModel(a[1],false)||w.model()->editableCheckpoint())return 3;auto m=w.model();int orig=w.selectedTensor();
 QPushButton*entry=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Export from OLMoE source shard")entry=b;if(!entry||!entry->isEnabled())return 4;
 int step=0;QElapsedTimer elapsed;elapsed.start();QTimer poll;poll.setInterval(40);QObject::connect(&poll,&QTimer::timeout,[&]{
  auto err=[&](int c){std::fprintf(stderr,"OLMoE Qt step %d failed: %d\n",step,c);app.exit(c);};if(elapsed.elapsed()>210000){err(23);return;}
  auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d){
      if(step==4){auto raw=app.clipboard()->text().toUtf8();auto rec=QJsonDocument::fromJson(raw).object();QFile f(a[5]);if(rec["layer"]!=layer||rec["slot"]!=slot||!rec["completeCheckpointVerified"].isBool()||rec["completeCheckpointVerified"].toBool()||rec["ranges"].toArray().size()!=3||!QFileInfo::exists(dest)||w.selectedTensor()!=orig||!f.open(QIODevice::NewOnly|QIODevice::WriteOnly)||f.write(raw)!=raw.size()){err(16);return;}app.exit(0);}
      if(step==5&&elapsed.elapsed()>1200){if(QFileInfo::exists(dest)||w.selectedTensor()!=orig){err(17);return;}if(entry->isEnabled())app.exit(0);}return;}
  if(step==0&&d->accessibleName()=="Select OLMoE shard expert"){
     auto*c=d->findChild<QComboBox*>();auto*s=d->findChild<QSpinBox*>();auto*t=d->findChild<QTableWidget*>();QPushButton*save=nullptr;for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Choose new .moex…")save=b;
     if(!c||!s||!t||!save||c->count()!=4||c->itemData(0)!=12||c->itemData(3)!=15||s->maximum()!=63){err(6);return;}c->setCurrentIndex(c->findData(layer));s->setValue(slot);
     for(int j=0;j<3;++j){auto role=QStringList{"gate","up","down"}[j];QString key=QString("model.layers.%1.mlp.experts.%2.%3_proj.weight").arg(layer).arg(slot).arg(role);auto it=std::find_if(m->tensors.begin(),m->tensors.end(),[&](const Tensor&x){return x.name==key;});if(it==m->tensors.end()||t->item(j,0)->text()!=role||t->item(j,1)->text()!=shapeString(it->shape)||t->item(j,2)->text()!=QString::number(it->offset)){err(7);return;}}
     auto bounds=app.primaryScreen()->availableGeometry().size();if(d->width()>bounds.width()||d->height()>bounds.height()||!d->rect().contains(QRect(save->mapTo(d,QPoint()),save->size()))){err(8);return;}if(!cancel&&!d->grab().save(a[5]+".png")){err(9);return;}step=1;QTimer::singleShot(0,save,&QPushButton::click);return;}
  if(step==1&&qobject_cast<QFileDialog*>(d)){auto*f=static_cast<QFileDialog*>(d);QFileInfo info(dest);f->setDirectory(info.absolutePath());auto*edit=f->findChild<QLineEdit*>("fileNameEdit");edit->setText(info.fileName());if(QFileInfo(f->selectedFiles().value(0)).absoluteFilePath()!=dest){err(10);return;}step=2;QMetaObject::invokeMethod(f,"accept",Qt::QueuedConnection);return;}
  if(step==2&&cancel){auto*pd=qobject_cast<QProgressDialog*>(d);if(pd&&pd->labelText().contains("Verifying bound input")&&pd->value()>0){step=5;std::printf("Cancelled during actual shard validation at %d\n",pd->value());for(auto*b:pd->findChildren<QPushButton*>())if(b->text()=="Cancel"){QTimer::singleShot(0,b,&QPushButton::click);return;}err(14);}return;}
  if(step==2&&!cancel&&d->accessibleName()=="OLMoE export receipt"){auto*receipt=qobject_cast<QMessageBox*>(d);if(!receipt){err(12);return;}for(auto*b:receipt->buttons())if(b->text()=="Copy receipt JSON"){step=4;QTimer::singleShot(0,b,&QAbstractButton::click);return;}err(13);}
 });poll.start();QTimer::singleShot(0,entry,&QPushButton::click);return app.exec();
}

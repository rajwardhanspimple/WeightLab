// Optional read-only real UI assay; requires a separate predownloaded T5-Small checkpoint.
#include "studio.hpp"
#include <QtCore/QSet>
#include <QtGui/QMouseEvent>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QApplication a(argc,argv);installTheme(a);auto args=a.arguments();if(args.size()!=3||QFileInfo::exists(args[2]))return 2;
    MainWindow w;w.resize(1092,550);w.show();if(!w.openModel(args[1],false))return 3;const auto*m=w.model();
    if(m->tensors.size()!=132||m->roleCounts.value("Feedforward")!=24)return 4;
    w.setMode(ViewMode::Layer);int count=0;QSet<QString>groups;
    for(int id=0;id<m->tensors.size();id++){const auto&t=m->tensors[id];if(!t.name.contains(".DenseReluDense."))continue;w.search()->setText(t.name);a.processEvents();
        QTreeWidgetItem*node=nullptr;QTreeWidgetItemIterator it(w.tree());for(;*it;++it)if((*it)->data(0,Qt::UserRole).toInt()==id&&(*it)->parent())node=*it;if(!node)return 5;
        node->parent()->setExpanded(true);w.tree()->scrollToItem(node);a.processEvents();auto*view=w.tree()->viewport();const auto center=w.tree()->visualItemRect(node).center();if(!view->rect().contains(center))return 6;
        QMouseEvent down(QEvent::MouseButtonPress,center,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier),up(QEvent::MouseButtonRelease,center,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);
        QApplication::sendEvent(view,&down);QApplication::sendEvent(view,&up);a.processEvents();w.viewport()->repaint();
        bool label=false;for(auto*l:w.findChildren<QLabel*>())if(l->text().contains("FEEDFORWARD")&&l->text().contains("F32")&&l->isVisible())label=true;
        if(w.tree()->currentItem()!=node||w.selectedTensor()!=id||t.expert!=-1||t.role!="Feedforward"||!t.roleEvidence.contains("T5")||!w.viewport()->visibleTensor(id)||!label)return 7;
        groups.insert(m->groupLabel(w.selectedLayer()));count++;
    }
    if(count!=24||groups.size()!=12||!w.grab().save(args[2]))return 8;std::cout<<"24 actual tree clicks, 12 disjoint encoder/decoder blocks, 24 visible selected tensors, 24 Feedforward/F32 inspector indicators; no expert IDs.\n";
}

// Actual native application tree-click and all scene modes on the verified real file.
#include "studio.hpp"
#include <QtCore/QSet>
#include <QtGui/QMouseEvent>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){
    QApplication a(argc,argv);installTheme(a);auto args=a.arguments();if(args.size()!=3||QFileInfo::exists(args[2]))return 2;
    MainWindow w;w.resize(1092,550);w.show();if(!w.openModel(args[1],false))return 3;const auto*m=w.model();if(m->tensors.size()!=76||m->layers.size()!=7||m->roleCounts.value("Feedforward")!=24)return 4;
    w.setMode(ViewMode::Stack);a.processEvents();w.viewport()->repaint();int slabs=w.viewport()->visibleBoxCount();auto stack=w.viewport()->topologyBounds();w.setMode(ViewMode::Exploded);a.processEvents();w.viewport()->repaint();auto exploded=w.viewport()->topologyBounds();if(slabs!=21||w.viewport()->visibleBoxCount()!=slabs||exploded.width()<=stack.width())return 5;
    w.setMode(ViewMode::Layer);QSet<QString>groups;int count=0;
    for(int id=0;id<m->tensors.size();id++){const auto&t=m->tensors[id];if(t.scope!="Language layer")continue;w.search()->setText(t.name);a.processEvents();QTreeWidgetItem*node=nullptr;QTreeWidgetItemIterator it(w.tree());for(;*it;++it)if((*it)->data(0,Qt::UserRole).toInt()==id&&(*it)->parent())node=*it;if(!node)return 6;
        node->parent()->setExpanded(true);w.tree()->scrollToItem(node);a.processEvents();auto*view=w.tree()->viewport();const auto pos=w.tree()->visualItemRect(node).center();if(!view->rect().contains(pos))return 7;
        QMouseEvent down(QEvent::MouseButtonPress,pos,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier),up(QEvent::MouseButtonRelease,pos,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);QApplication::sendEvent(view,&down);QApplication::sendEvent(view,&up);a.processEvents();w.viewport()->repaint();
        if(w.tree()->currentItem()!=node||w.selectedTensor()!=id||t.expert!=-1||!w.viewport()->visibleTensor(id)||w.viewport()->visibleBoxCount()!=12)return 8;
        groups.insert(m->groupLabel(w.selectedLayer()));count++;
    }
    if(count!=72||groups.size()!=6||!w.grab().save(args[2]))return 9;std::cout<<"72 actual native tensor clicks, 6 decoder layers, exact Stack/Exploded 21 role slabs, all 12 own-layer tensors visible, no expert IDs.\n";
}

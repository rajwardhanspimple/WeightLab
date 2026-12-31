// Included inside namespace wl. Keep the complete match index, but allocate
// QTreeWidgetItem children only for one page of each opened layer.
namespace { constexpr int hierarchyPageSize=128; }
void MainWindow::populateHierarchy(int layer,int page){
    auto*p=hierarchyGroups_.value(layer);auto found=hierarchyMatches_.constFind(layer);
    if(!p||found==hierarchyMatches_.cend()||found->isEmpty())return;
    const auto& ids=found.value();page=qBound(0,page,(ids.size()-1)/hierarchyPageSize);
    if(p->childCount()&&hierarchyPages_.value(layer,-1)==page)return;
    QScopedValueRollback<bool> guard(rebuilding_,true);
    qDeleteAll(p->takeChildren());hierarchyPages_[layer]=page;
    const int first=page*hierarchyPageSize,stop=qMin(first+hierarchyPageSize,ids.size());
    const QRegularExpression prefix("(?:layers?|blk|blocks?|h)\\."+QString::number(layer)+"\\.");
    for(int j=first;j<stop;++j){
        int i=ids[j];const auto&t=model_->tensors[i];QString brief=t.name;
        if(layer>=0){const auto m=prefix.match(brief);if(m.hasMatch())brief=brief.mid(m.capturedEnd());}
        if(t.scope=="Encoder block"||t.scope=="Decoder block"){const int where=brief.indexOf(".layer.");if(where>=0)brief=brief.mid(where+1);}
        auto*item=new QTreeWidgetItem(p);item->setText(0,"●  "+brief);
        item->setForeground(0,QBrush(roleColor(t.role).lighter(122)));
        item->setToolTip(0,t.name+"\n"+t.dtype+" "+shapeString(t.shape)+" • "+humanBytes(t.bytes));
        item->setData(0,Qt::UserRole,i);item->setData(0,Qt::UserRole+1,layer);
    }
}
void MainWindow::updateHierarchyControls(){
    const auto it=hierarchyMatches_.constFind(selectedLayer_);
    const int n=it==hierarchyMatches_.cend()?0:it->size();
    const int page=hierarchyPages_.value(selectedLayer_,0);
    hierarchyControls_->setVisible(n>hierarchyPageSize);
    hierarchyPrev_->setEnabled(page>0);
    hierarchyNext_->setEnabled((page+1)*hierarchyPageSize<n);
    hierarchyRange_->setText(QString("%1–%2 / %3").arg(n?page*hierarchyPageSize+1:0).arg(qMin((page+1)*hierarchyPageSize,n)).arg(n));
    hierarchyRange_->setToolTip((model_?model_->groupLabel(selectedLayer_):QString())+" · matching tensor rows");
}
void MainWindow::browseHierarchy(int delta){
    const auto it=hierarchyMatches_.constFind(selectedLayer_);
    if(it==hierarchyMatches_.cend()||it->isEmpty())return;
    int page=qBound(0,hierarchyPages_.value(selectedLayer_,0)+delta,(it->size()-1)/hierarchyPageSize);
    // Select the first real tensor; the inspector, 3D and keyboard focus now agree.
    selectTensor(it.value()[page*hierarchyPageSize]);tree_->setFocus(Qt::OtherFocusReason);
}
void MainWindow::annotateSelection(){refreshCanvasDetail();
    if(focusTensor_)focusTensor_->setEnabled(model_&&!model_->stale&&selectedTensor_>=0);
    viewport_->setSelection(selectedLayer_,selectedTensor_);updatePageControls();
    if(!model_)return;
    QScopedValueRollback<bool> guard(rebuilding_,true);
    auto*group=hierarchyGroups_.value(selectedLayer_);
    if(!group){tree_->setCurrentItem(nullptr);updateHierarchyControls();return;}
    const auto& ids=hierarchyMatches_.constFind(selectedLayer_).value();
    const int pos=selectedTensor_<0?-1:ids.indexOf(selectedTensor_);
    if(selectedTensor_>=0&&pos<0){
        // A search may hide the inspected tensor. Preserve its identity so
        // clearing/narrowing to a match restores the correct layer and page.
        tree_->setCurrentItem(nullptr);updateHierarchyControls();return;
    }
    const int page=pos<0?hierarchyPages_.value(selectedLayer_,0):pos/hierarchyPageSize;
    populateHierarchy(selectedLayer_,page);
    group->setExpanded(true);auto*row=pos<0?group:group->child(pos%hierarchyPageSize);
    updateHierarchyControls();
    if(row){tree_->setCurrentItem(row);tree_->scrollToItem(row);}
}
void MainWindow::treeRebuild(){
    QScopedValueRollback<bool> guard(rebuilding_,true);
    hierarchyMatches_.clear();hierarchyGroups_.clear();hierarchyPages_.clear();tree_->clear();
    if(!model_){updateHierarchyControls();return;}
    const QString filter=search_->text().trimmed();int total=0;
    for(auto it=model_->layers.cbegin();it!=model_->layers.cend();++it){
        const int l=it.key();const QString title=model_->groupLabel(l);QVector<int> matches;
        if(filter.isEmpty()||title.contains(filter,Qt::CaseInsensitive))matches=it.value();
        else for(int i:it.value()){const auto&t=model_->tensors[i];
            if(t.name.contains(filter,Qt::CaseInsensitive)||t.dtype.contains(filter,Qt::CaseInsensitive)||t.role.contains(filter,Qt::CaseInsensitive))
                matches.append(i);}
        if(matches.isEmpty())continue;
        auto*parent=new QTreeWidgetItem(tree_);const int n=matches.size();total+=n;
        parent->setText(0,title+"  ·  "+(n==it->size()?QString::number(n):QString("%1/%2").arg(n).arg(it->size())));
        parent->setData(0,Qt::UserRole,-1);parent->setData(0,Qt::UserRole+1,l);parent->setForeground(0,QBrush(Ink));
        parent->setChildIndicatorPolicy(QTreeWidgetItem::ShowIndicator);parent->setToolTip(0,title+QString(" · %1 matching tensors · expand to browse").arg(n));
        hierarchyGroups_.insert(l,parent);hierarchyMatches_.insert(l,std::move(matches));
    }
    treeCount_->setText(filter.isEmpty()?QString("%1 tensors · %2 groups").arg(total).arg(hierarchyGroups_.size())
                                       :QString("%1 of %2 match · %3 groups").arg(total).arg(model_->tensors.size()).arg(hierarchyGroups_.size()));
    // Expand a single matching group even if the inspector has a hidden selection.
    if(!filter.isEmpty()&&hierarchyGroups_.size()==1){int l=hierarchyGroups_.firstKey();populateHierarchy(l,0);hierarchyGroups_[l]->setExpanded(true);}
    annotateSelection();
    // Restoring the pager after filtering reduces the tree height. Recenter
    // the same surviving selection after Qt has applied that layout request.
    const QPersistentModelIndex pinned(tree_->currentIndex());
    if(pinned.isValid()&&selectedTensor_>=0)QTimer::singleShot(0,tree_,[this,pinned]{
        if(pinned.isValid()&&pinned==tree_->currentIndex()&&tree_->currentItem())
            tree_->scrollToItem(tree_->currentItem(),QAbstractItemView::PositionAtCenter);
    });
}

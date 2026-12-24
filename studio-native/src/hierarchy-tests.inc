void verifyHierarchyPages(QApplication&a,MainWindow&w,const QString&temp,const QString&proof){
    // Scalar placeholder descriptors, not trained weights. Earlier groups alone
    // consume the former 4,000-row global budget before layer 11 is reached.
    QJsonObject h;QByteArray payload;int n=0;
    for(int l=0;l<12;++l)for(int ex=0;ex<120;++ex)for(auto proj:{"gate","up","down"}){
        QString name=QString("model.layers.%1.mlp.experts.%2.%3_proj.weight").arg(l).arg(ex).arg(proj);
        h[name]=QJsonObject{{"dtype","F32"},{"shape",QJsonArray{1}},{"data_offsets",QJsonArray{4*n,4*n+4}}};
        payload.append(QByteArray::fromHex("0000803f"));++n;
    }
    const auto j=QJsonDocument(h).toJson(QJsonDocument::Compact);QByteArray len(8,0);
    qToLittleEndian<quint64>(j.size(),reinterpret_cast<uchar*>(len.data()));
    const auto path=QDir(temp).filePath("late-layer-control.safetensors");putNew(path,len+j+payload);
    assertTest(w.openModel(path,false),"open scalar hierarchy control");a.processEvents();
    auto*tree=w.tree();assertTest(tree->topLevelItemCount()==12,"all hierarchy layer headings exist");
    auto*group=tree->topLevelItem(11);assertTest(group->data(0,Qt::UserRole+1).toInt()==11&&group->childCount()==0,"late group not eagerly materialized");
    tree->scrollToItem(group,QAbstractItemView::PositionAtCenter);a.processEvents();
    auto box=tree->visualItemRect(group);assertTest(tree->viewport()->rect().intersects(box),"late heading reachable");
    const QPoint pt(qMin(tree->viewport()->width()-5,box.left()+30),box.center().y());
    QMouseEvent press(QEvent::MouseButtonPress,pt,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier);
    QMouseEvent release(QEvent::MouseButtonRelease,pt,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);
    QApplication::sendEvent(tree->viewport(),&press);QApplication::sendEvent(tree->viewport(),&release);a.processEvents();
    auto*next=w.findChild<QPushButton*>("hierNext"),*prev=w.findChild<QPushButton*>("hierPrev");
    assertTest(w.selectedLayer()==11&&group->childCount()==128&&next&&prev&&next->isVisible()&&next->isEnabled()&&!prev->isEnabled(),"click loads late layer and boundary controls");
    next->click();a.processEvents();next->click();a.processEvents();
    assertTest(group->childCount()==104&&!next->isEnabled()&&prev->isEnabled(),"final partial hierarchy page");
    tree->setCurrentItem(group->child(103));a.processEvents();int pinned=w.selectedTensor();
    const auto name=w.model()->tensors[pinned].name;assertTest(tree->currentItem()->toolTip(0).startsWith(name),"last tensor presented by actual tree");
    w.search()->setText(name);a.processEvents();assertTest(w.selectedTensor()==pinned&&tree->currentItem()&&tree->currentItem()->data(0,Qt::UserRole).toInt()==pinned&&tree->topLevelItem(0)->childCount()==1,"narrow search preserves tensor identity");
    w.search()->setText("no-tensor-name-matches");a.processEvents();assertTest(tree->topLevelItemCount()==0&&w.selectedTensor()==pinned,"no match preserves inspection bookmark");
    w.search()->clear();a.processEvents();group=tree->topLevelItem(11);
    assertTest(w.selectedTensor()==pinned&&tree->currentItem()==group->child(103)&&group->childCount()==104&&!next->isEnabled(),"clearing search reopens selected page and exact tensor");
    w.resize(1092,550);a.processEvents();w.search()->setText(name);a.processEvents();w.search()->clear();a.processEvents();a.processEvents();
    group=tree->topLevelItem(11);const auto rowBox=tree->visualItemRect(tree->currentItem());
    assertTest(rowBox.top()>=0&&rowBox.bottom()<tree->viewport()->height(),"entire selected hierarchy row visible after short-screen filter clear");
    w.resize(1440,910);a.processEvents();screenshot(w,proof,"18-late-layer-hierarchy.png");
    prev->click();a.processEvents();prev->click();a.processEvents();
    assertTest(!prev->isEnabled()&&next->isEnabled()&&group->childCount()==128,"return to first late-layer page");
}

// The view must be more than two pictures: select, orbit, zoom, resize, copy.
// Rebuild the expected counts by scanning original descriptors (not layerStats).
void verifyLinkedAtlas(QApplication&app,const Model&m,const QString&proof){
    bool passed=false;QWidget host;host.resize(1280,720);host.show();const int initial=m.layers.firstKey();
    QTimer::singleShot(0,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;
        AtlasViewport*left=nullptr,*right=nullptr;QComboBox*group=nullptr,*choose=nullptr;QPushButton*copy=nullptr,*fit=nullptr;
        for(auto*p:d->findChildren<QWidget*>()){if(p->accessibleName()=="Linked Stack viewport")left=static_cast<AtlasViewport*>(p);else if(p->accessibleName()=="Linked Exploded viewport")right=static_cast<AtlasViewport*>(p);}
        for(auto*p:d->findChildren<QComboBox*>()){if(p->accessibleName()=="Shared scoped atlas selection")group=p;else if(p->accessibleName()=="Compact linked atlas layout")choose=p;}
        for(auto*p:d->findChildren<QPushButton*>()){if(p->text()=="Copy comparison")copy=p;else if(p->text()=="Fit both")fit=p;}
        if(!left||!right||!group||!choose||!copy||!fit){d->reject();return;}
        auto same=[&]{auto a=left->camera(),b=right->camera();return a.yaw==b.yaw&&a.pitch==b.pitch&&a.zoom==b.zoom;};
        d->resize(1200,590);app.processEvents();left->repaint();right->repaint();
        if(!left->isVisible()||!right->isVisible()||choose->isVisible()||!same()){d->reject();return;}
        const auto old=left->camera();QKeyEvent key(QEvent::KeyPress,Qt::Key_Right,Qt::NoModifier);app.sendEvent(right,&key);
        QPoint pt=left->rect().center();QWheelEvent wheel(QPointF(pt),QPointF(left->mapToGlobal(pt)),QPoint{},QPoint(0,120),Qt::NoButton,Qt::NoModifier,Qt::NoScrollPhase,false);app.sendEvent(left,&wheel);
        app.processEvents();if(!same()||left->camera().yaw==old.yaw||left->camera().zoom<=old.zoom||left->visibleBoxCount()!=right->visibleBoxCount()||left->topologyBounds().isEmpty()||right->topologyBounds().isEmpty()){d->reject();return;}
        int keyId=m.layers.lastKey();group->setCurrentIndex(group->findData(keyId));copy->click();auto r=QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object();
        U64 bytes=0;QMap<QString,int> counts;for(int id:m.layers[keyId]){bytes+=m.tensors[id].bytes;counts[m.tensors[id].role]++;}
        bool countsOk=r["scopedGroup"]==m.groupLabel(keyId)&&r["storedTensorCount"]==m.layers[keyId].size()&&r["storedBytes"]==QString::number(bytes);for(auto i=counts.cbegin();i!=counts.cend();++i)countsOk=countsOk&&r["roles"].toObject()[i.key()].toObject()["tensors"]==i.value();
        bool both=d->grab().save(QDir(proof).filePath("46-linked-wide.png"));d->resize(820,420);app.processEvents();choose->setCurrentIndex(1);app.processEvents();
        bool compact=!left->isVisible()&&right->isVisible()&&choose->isVisible()&&same()&&left->focusPolicy()==Qt::NoFocus&&group->currentData().toInt()==keyId;
        fit->click();copy->click();r=QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object();compact=compact&&r["layoutMode"]=="compact alternate"&&same()&&left->camera().zoom==1.f&&left->camera().yaw==AtlasCamera{}.yaw;
        passed=countsOk&&both&&compact&&d->grab().save(QDir(proof).filePath("47-linked-compact.png"));d->reject();
    });showLinkedAtlas(m,initial,AtlasCamera{},58,&host);assertTest(passed,"linked camera, same physical groups, real wide/compact switching, exact role counts and copy");
}

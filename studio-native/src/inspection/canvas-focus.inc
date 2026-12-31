// Maximize the ACTUAL atlas; no second scene, fabricated nodes or alternate camera.
void MainWindow::setCanvasFocus(bool focused){
    if(!model_||canvasFocus_==focused||!canvasFocusButton_){return;}
    auto*split=qobject_cast<QSplitter*>(explorerPanel_->parentWidget());if(!split)return;
    if(focused)rememberWideSplit();
    canvasFocus_=focused;canvasFocusButton_->setText(focused?"Restore panels":"Focus canvas");canvasFocusButton_->setChecked(focused);
    canvasFocusButton_->setToolTip(focused?"Restore explorer and inspector (Alt+5)":"Maximize the actual atlas while retaining its camera and selection (Alt+5)");
    topChrome_->setVisible(!focused);commandChrome_->setVisible(!focused);atlasHeading_->setText(focused?"Atlas focus":"Spatial architecture");focusActions_->setVisible(focused);focusStrip_->setVisible(focused);paneSwitch_->setVisible(narrow_&&!focused);regularHero_->setVisible(!narrow_);
    if(focused){restoringWide_=false;explorerPanel_->hide();inspectorPanel_->hide();refreshCanvasDetail();QTimer::singleShot(0,this,[this]{refreshCanvasDetail();});viewport_->setFocus();}
    else if(narrow_){showNarrowSide(inspectSide_);}
    else{
        restoringWide_=true;explorerPanel_->show();inspectorPanel_->show();
        const auto old=wideSplitSizes_;const int oldWidth=savedWideWidth_;
        auto apply=[this,split,old,oldWidth]{if(canvasFocus_||narrow_)return;if(old.size()==3)split->setSizes({old[0],qMax(320,old[1]+width()-oldWidth),old[2]});else split->setSizes({250,qMax(320,width()-565),300});};
        apply();QTimer::singleShot(0,this,[this,apply]{if(!canvasFocus_&&!narrow_&&restoringWide_){apply();restoringWide_=false;rememberWideSplit();}});
    }
}
void MainWindow::refreshCanvasDetail(){
    if(!focusReadout_||!model_){return;}
    QString title,data;
    if(selectedTensor_>=0&&selectedTensor_<model_->tensors.size()){
        const auto&t=model_->tensors[selectedTensor_];title=model_->groupLabel(t.group)+" · "+t.name;
        data=t.role+" · "+t.dtype+" "+shapeString(t.shape)+" · "+humanBytes(t.bytes)+" · offset "+QString::number(t.offset);
        if(t.shard>=0&&t.shard<model_->shards.size())data+=" · "+model_->shards[t.shard].name;
        if(model_->stale)data+=" · SOURCE CHANGED — REOPEN";
        else data+=focusSample_.isEmpty()?" · sample not verified":(" · "+focusSample_);
    }else if(model_->layers.contains(selectedLayer_)){
        title=model_->groupLabel(selectedLayer_);const auto s=model_->layerStats.value(selectedLayer_);data=QString("%1 stored tensors · %2 · select an individual tensor for its exact values").arg(model_->layers.value(selectedLayer_).size()).arg(humanBytes(s.bytes));
    }else{title="Model overview";data="Actual stored descriptor atlas";}
    auto set=[](QLabel*l,const QString&full){l->setAccessibleDescription(full);l->setToolTip(full);l->setText(l->fontMetrics().elidedText(full,Qt::ElideMiddle,qMax(1,l->width())));};
    set(focusTitle_,model_->filename+" · "+title);set(focusReadout_,data);focusFrame_->setEnabled(model_->layers.contains(selectedLayer_));focusInspect_->setText(selectedTensor_>=0?"Tensor detail":"Inspector");
}

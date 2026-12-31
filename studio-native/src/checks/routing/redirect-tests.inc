void verifyRedirectCore(const QDir&fixtures,const QString&tmp){
    for(const QString&n:QStringList{"small","repacked","derived"}){
        const auto src=fixtures.filePath(n+".safetensors");auto b=readBinding(fixtures.filePath(n+".binding.json"));const int A=0,B=4;
        auto plan=reindexSlots(src,b,A,B,{},{},{},true);auto standard=reindexSlots(src,b,A,B);assertTest(plan.review!=standard.review&&plan.edits.size()==2&&plan.routerOnly&&plan.audition.size()==4,"redirect plan binds operation and exactly two rows");
        const QString out=QDir(tmp).filePath("redirect-"+n+".safetensors");bool failed=false;try{reindexSlots(src,b,A,B,out,standard.review,{},true);}catch(const Error&){failed=true;}assertTest(failed&&!QFileInfo::exists(out),"coordinate-exchange plan cannot authorize router-only edit");
        const auto receipt=reindexSlots(src,b,A,B,out,plan.review,{},true);auto m=loadModel(src);auto original=readBytes(src),expected=original;int preserved=int(original.size());
        for(const auto&t:m.tensors)if(t.name=="model.layers.0.mlp.gate.weight"){int stride=int(t.bytes)/b.count,l=int(t.offset)+A*stride,r=int(t.offset)+B*stride;
            expected.replace(l,stride,original.mid(r,stride));expected.replace(r,stride,original.mid(l,stride));preserved-=2*stride;}
        assertTest(receipt.outputSha==hashFile(out)&&U64(preserved)==receipt.protectedBytes&&readBytes(out)==expected&&readBytes(src)==original,"complete router-only output reconstructed from original rows");
        if(n!="small")continue;
        int changed=0;
        for(int k=0;k<24;++k){QVector<double>x;for(int j=0;j<b.hidden;++j)x<<std::sin((j+1)*(k+1)*.41)+j*.01;QVector<int>before,after;
            auto y0=router_oracle::layer(src,x,&before),y1=router_oracle::layer(out,x,&after);
            for(int j=0;j<before.size();j++)assertTest(after[j]==(before[j]==A?B:before[j]==B?A:before[j]),"analytic redirect agrees with actual altered tensor router");
            for(int j=0;j<y0.size();j++)if(std::abs(y0[j]-y1[j])>1e-8){++changed;break;}}
        assertTest(changed>0,"traffic edit changes actual synthetic MoE layer output (not harmless coordinate exchange)");
    }
}
void verifyRedirectReview(MainWindow&w,const QString&proof){auto*act=static_cast<QPushButton*>(nullptr);for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Redirect router traffic without moving experts")act=b;
    assertTest(act&&act->isVisible(),"separate traffic-only edit is visible for a bound target");QEventLoop loop;QTimer check;bool selected=false,verified=false;QTimer::singleShot(12000,&loop,&QEventLoop::quit);
    QObject::connect(&check,&QTimer::timeout,&loop,[&]{auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;
        if(!selected&&d->windowTitle()=="Router Lab · choose traffic redirect"){auto v=d->findChildren<QSpinBox*>();if(v.size()!=2)return;v[0]->setValue(0);v[1]->setValue(4);selected=true;for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Review routing policy…"){b->click();return;}}
        if(d->windowTitle()!="Review router-only redirect")return;
        auto*t=d->findChild<QTableWidget*>();for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy plan JSON")b->click();
        auto doc=QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8()).object();verified=t&&t->rowCount()==4&&doc["schema"]=="weightlab.router-redirect/1"&&doc["edits"].toArray().size()==2&&d->isVisible()&&d->grab().save(QDir(proof).filePath("26-router-policy-review.png"));
        d->reject();loop.quit();});check.start(10);QTimer::singleShot(0,&loop,[&]{act->click();});loop.exec();assertTest(verified,"actual router policy review: two protected rows, four top-k diagnostics, copy without dismissal");}

// Construct two disjoint nonzero duplicate activations; the expected target is built
// independently from explicit rows, never from the planner's retained coordinates.
void verifyExactFolds(const QDir&fixtures,const QString&tmp,const QString&proof){
    using namespace width_oracle;const auto bind=readBinding(fixtures.filePath("small.binding.json"));QDir d(tmp);
    const QVector<int> all{0,1,2,3,4,5,6,7},keep{0,1,2,3,5,7};
    for(const auto&type:QStringList{"F32","F16","BF16"}){
        const auto base=[&](int role,int ch,int h,int slot){if(slot||role==2)return coeff(role,ch,h,slot,false,false);
            int same=ch==4?0:ch==6?1:ch;return coeff(role,same,h,slot,false,false);};
        auto target=[&](int role,int ch,int h,int slot){double a=base(role,ch,h,slot);if(!slot&&role==2&&(ch==0||ch==1))a+=base(role,ch==0?4:6,h,slot);return a;};
        auto input=make(d.filePath("fold-"+type+"-original.safetensors"),bind,type,all,{},false,false,false,base);
        auto archive=d.filePath("fold-"+type+".moex");exportExpertMoex(loadModel(input.path),input.b,0,archive);
        auto assess=inspectExactWidth(archive,6);assertTest(assess["planFound"].toBool()&&!assess["canStage"].toBool()&&assess["foldedPairs"].toArray().size()==2,"proved two duplicate pairs without a staging target");
        auto ref=make(d.filePath("fold-"+type+"-target.safetensors"),bind,type,keep,input.b.sha,false,false,false,target);
        auto p=transferExpert(archive,ref.path,ref.b,2);assertTest(p.allowed&&p.verdict.contains("duplicate-channel")&&p.widthMapping["foldedPairs"].toArray().size()==2,"exact-fold witnessed new target");
        QString out=d.filePath("fold-"+type+"-staged.safetensors");auto receipt=transferExpert(archive,ref.path,ref.b,2,out,p.manifest);
        QByteArray expected=ref.bytes;for(int k=0;k<3;k++)expected.replace(ref.dest[k].first,ref.dest[k].second,ref.donor[k]);
        assertTest(readBytes(out)==expected&&readBytes(ref.path)==ref.bytes&&readBytes(input.path)==input.bytes,"folded down, stored gate/up and all protected bytes");
        for(int j=0;j<20;j++){QVector<double>x;for(int k=0;k<6;k++)x<<std::sin((j+2)*(k+1)*.447);auto src=expert(input.path,0,x),dst=expert(out,2,x);for(int k=0;k<6;k++)assertTest(std::abs(src[k]-dst[k])<2e-12,"duplicate-channel value-space equality");}
        for(int control=0;control<4;control++){
            auto edge=[&](int role,int ch,int h,int slot){
                if(slot||h||(!(ch==0||ch==4)))return base(role,ch,h,slot);
                if(control==2&&role==0)return ch==0?0.:-0.; // distinct raw gate rows, neither all zero
                if(role!=2||control==2)return base(role,ch,h,slot);
                if(control==0)return type=="F16"?65504.:type=="BF16"?std::ldexp(255.,120):double(std::numeric_limits<float>::max());
                if(control==1)return ch==0?1.:std::ldexp(1.,type=="BF16"?-8:type=="F16"?-11:-24);
                return ch==0?1.:-1.; // exact cancellation is permitted
            };
            const QString id=type+QString::number(control);auto f=make(d.filePath("fold-edge-"+id+".safetensors"),bind,type,all,{},false,false,false,edge);auto archivePath=d.filePath("fold-edge-"+id+".moex");
            exportExpertMoex(loadModel(f.path),f.b,0,archivePath);auto a=inspectExactWidth(archivePath,6);
            assertTest(a["planFound"].toBool()==(control==3),"dtype overflow / half-ULP / distinct raw zero / exact cancellation");
        }
        if(type=="F32"){TransferReview v(p,"duplicate activation archive","witnessed derivative");v.show();QApplication::processEvents();auto*stage=v.findChild<QPushButton*>("stageTransfer");auto*screen=QGuiApplication::primaryScreen();QSize e=screen?screen->availableGeometry().size():QSize();if(e.isEmpty()&&screen)e=screen->geometry().size();const QRect button=stage?QRect(stage->mapTo(&v,QPoint()),stage->size()):QRect();auto*foldLabel=static_cast<QLabel*>(nullptr);for(auto*z:v.findChildren<QLabel*>())if(z->accessibleName()=="Folded source channels")foldLabel=z;
            std::cout<<"Transfer review geometry: work="<<e.width()<<"x"<<e.height()<<" window="<<v.width()<<"x"<<v.height()<<" stage=["<<button.x()<<","<<button.y()<<","<<button.width()<<","<<button.height()<<"] minimum="<<v.minimumSizeHint().width()<<"x"<<v.minimumSizeHint().height()<<" platform="<<QGuiApplication::platformName().toStdString()<<std::endl;
            assertTest(stage&&stage->isVisible()&&stage->isEnabled()&&e.isValid()&&v.width()<=e.width()&&v.height()<=e.height()&&v.rect().contains(button)&&foldLabel&&foldLabel->text().contains("0 + 4")&&foldLabel->text().contains("1 + 6"),"Transfer review visible fold membership, work area and stage button geometry");assertTest(v.grab().save(QDir(proof).filePath("49-exact-pair-fold.png")),"duplicate fold review screenshot");
            for(int bad=0;bad<2;bad++){auto changed=[&](int role,int ch,int h,int slot){if(!slot&&!h){if(!bad&&role==2&&ch==0)return 1.;if(!bad&&role==2&&ch==4)return std::ldexp(1.,-100);if(bad&&role==1&&ch==4)return double(std::nextafter(float(base(role,ch,h,slot)),1.f));}return base(role,ch,h,slot);};
                QString key=QString::number(bad);auto inconsistent=make(d.filePath("fold-guard"+key+".safetensors"),bind,type,all,{},false,false,false,changed);auto arch=d.filePath("fold-guard"+key+".moex");exportExpertMoex(loadModel(inconsistent.path),inconsistent.b,0,arch);
                auto blocked=inspectExactWidth(arch,6);assertTest(!blocked["planFound"].toBool()&&blocked["remainingRemovals"]==1,bad?"single input ULP must prevent exact folding":"1 + 2^-100 must not silently round to 1 in binary64");}
        }
    }
}

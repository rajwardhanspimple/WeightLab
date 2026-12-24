#include "t5-dense-tests.inc"
void verifyScopes(MainWindow&w,QApplication&app,const QString&tmp,const QString&proof){
    verifyT5Dense(w,app,tmp,proof);
    const QStringList names{"encoder.block.2.layer.1.mlp.router.classifier.weight","decoder.block.2.layer.2.mlp.router.classifier.weight",
        "model.layers.2.mlp.gate.weight","encoder.block.2.layer.1.mlp.experts.expert_5.wi.weight","decoder.block.2.layer.0.SelfAttention.q.weight",
        "encoder.block.9.layer.1.mlp.wo.weight","decoder.block.9.layer.1.EncDecAttention.o.weight","shared.weight"};
    QJsonObject h;QByteArray data;for(int i=0;i<names.size();++i){h[names[i]]=QJsonObject{{"dtype","F32"},{"shape",QJsonArray{1}},{"data_offsets",QJsonArray{data.size(),data.size()+4}}};data+=numerical_oracle::encode(i+.25,"F32");}
    QByteArray header=QJsonDocument(h).toJson(QJsonDocument::Compact),len(8,0);qToLittleEndian<quint64>(header.size(),reinterpret_cast<uchar*>(len.data()));
    auto path=QDir(tmp).filePath("scope-names.safetensors");putNew(path,len+header+data);
    assertTest(w.openModel(path,false),"scope fixture opens in real atlas");app.processEvents();const auto*m=w.model();
    assertTest(m->tensors.size()==8&&m->layers.size()==6&&m->scopedLabels.size()==4,"global plus five separate model groups");
    QSet<int>keys;QMap<QString,int> positions;
    for(int i=0;i<m->tensors.size();++i)positions[m->tensors[i].name]=i;
    for(int i=0;i<3;++i){const auto&t=m->tensors[positions[names[i]]];assertTest(t.layer==2&&t.role=="Router","physical block ordinal not corrupted by scope");keys.insert(t.group);
        w.selectTensor(positions[names[i]]);w.setMode(ViewMode::Layer);app.processEvents();w.viewport()->repaint();
        assertTest(w.selectedLayer()==t.group&&w.tree()->currentItem()&&w.tree()->currentItem()->parent()->text(0).startsWith(m->groupLabel(t.group))&&w.viewport()->visibleTensor(positions[names[i]]),"tree and isolated geometry follow exact scoped block");
    }
    assertTest(keys.size()==3,"encoder 2, decoder 2 and language 2 must never merge");
    w.search()->setText("Encoder block 02");app.processEvents();assertTest(w.tree()->topLevelItemCount()==1&&w.tree()->topLevelItem(0)->childCount()==2,"scope filtering returns only encoder block 2");
    w.search()->clear();w.selectTensor(positions[names[3]]);w.setMode(ViewMode::Exploded);app.processEvents();
    screenshot(w,proof,"22-scoped-branches.png");const auto&ex=m->tensors[positions[names[3]]];assertTest(ex.expert==5&&ex.scope=="Encoder block"&&ex.role=="Expert","explicit encoder expert ID");
}

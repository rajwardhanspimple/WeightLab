#include <QtGui/QTextBlock>
#include <QtWidgets/QTextBrowser>
#include "app/workflow-directory.hpp"
#include "engines/routing/router-bias.hpp"
#include "engines/kimi/source/kimi-preflight.hpp"
#include "engines/scoring/batch-plan.hpp"
#include "engines/routing/route-field.hpp"
#include "studio.hpp"
#include "inspection/binary-page.hpp"
#include "inspection/io-metrics.hpp"
#include "inspection/atlas-scope-layout.hpp"
#include "engines/routing/routed-solver.hpp"
#include "engines/scoring/causal-prefix.hpp"
#include "engines/scoring/score-math.hpp"
#include "inspection/quant-lens.hpp"
#include "transfer-review.hpp"
#include "basis-alignment.hpp"
#include <QtCore>
#include <QtGui/QPixmap>
#include <QtGui/QScreen>
#include <QtGui/QMouseEvent>
#include <QtGui/QKeyEvent>
#include <QtWidgets/QScrollArea>
#include <QtWidgets/QSplitter>
#include <QtWidgets/QShortcut>
#include <QtWidgets/QStyleOptionButton>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QSplitter>
#include <QtWidgets/QScrollBar>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QComboBox>
#include <QtGui/QClipboard>
#include <QtWidgets/QDialogButtonBox>
#include <QtWidgets/QMessageBox>
#include "engines/scoring/cohort-statistics.hpp"
#include "app/workspace-scope.hpp"
#include "engines/routing/policy-cohort-stats.hpp"
#include <iostream>
#include <QtEndian>
#include <cstring>
using namespace wl;
namespace {
void assertTest(bool ok,QString msg){if(!ok)throw Error("Self-test: "+msg);}
void settleSample(MainWindow&w,int timeoutMs=10000){QElapsedTimer t;t.start();while(w.samplePending()&&t.elapsed()<timeoutMs){QApplication::processEvents(QEventLoop::AllEvents,10);QThread::msleep(1);}assertTest(!w.samplePending(),"async sample worker settled before timeout");QApplication::processEvents();}
void settleJob(MainWindow&w,int timeoutMs=10000){QElapsedTimer t;t.start();while(w.jobPending()&&t.elapsed()<timeoutMs){QApplication::processEvents(QEventLoop::AllEvents,10);QThread::msleep(1);}assertTest(!w.jobPending(),"async job worker settled before timeout");QApplication::processEvents();}
void screenshot(MainWindow&w,const QString&dir,const QString&name){settleSample(w);w.repaint();QApplication::processEvents();auto p=w.grab();assertTest(!p.isNull()&&p.width()>1000&&p.height()>600,"actual window render");assertTest(p.save(QDir(dir).filePath(name),"PNG"),"save rendered window");}
QByteArray readBytes(const QString&p){QFile f(p);assertTest(f.open(QIODevice::ReadOnly),"read test file");return f.readAll();}
void verifyBinaryEdit(const Model&m,const QString&dir){
    int index=0;
    while(index<m.tensors.size() && !binaryWritable(m,m.tensors[index]))++index;
    assertTest(index<m.tensors.size(),"editable floating-point fixture");
    BinaryPage page;
    page.index=index;
    page.before=binaryPageBytes(m,index,0);
    page.after=page.before;
    page.after[0]=char(page.after.at(0)^1);
    page.destination=QDir(dir).filePath("one-bit.safetensors");
    const auto original=readBytes(m.path);
    auto expected=original;
    expected[int(m.tensors[index].offset)]=page.after.at(0);
    exportBinaryPage(m,page,{});
    assertTest(readBytes(page.destination)==expected && readBytes(m.path)==original,"one bit only, original preserved");
    auto rejects=[&](const Model&source){
        try{exportBinaryPage(source,page,{});}catch(const Error&){return true;}
        return false;
    };
    assertTest(rejects(m) && readBytes(page.destination)==expected,"no overwrite");
    page.destination=QDir(dir).filePath("refused.safetensors");
    auto pinned=m;pinned.readOnlySourceShard=true;
    assertTest(rejects(pinned),"source shard protected");
    page.after.fill(char(255));
    assertTest(rejects(m),"nonfinite result refused");
    page.before[0]=char(page.before.at(0)^1);
    assertTest(rejects(m) && !QFileInfo::exists(page.destination),"stale page refused");
}
void putNew(const QString&p,const QByteArray&b){QFile f(p);assertTest(f.open(QIODevice::WriteOnly|QIODevice::NewOnly),"new fixture file");assertTest(f.write(b)==b.size(),"write fixture file");}
QByteArray smallGguf(quint32 version=3){
    QByteArray b="GGUF";auto u32=[&](quint32 x){char c[4];qToLittleEndian<quint32>(x,reinterpret_cast<uchar*>(c));b.append(c,4);};auto u64=[&](quint64 x){char c[8];qToLittleEndian<quint64>(x,reinterpret_cast<uchar*>(c));b.append(c,8);};auto str=[&](QByteArray s){u64(s.size());b+=s;};
    u32(version);u64(1);u64(1);str("general.architecture");u32(8);str("fixture");str("blk.0.attn_q.weight");u32(2);u64(2);u64(3);u32(0);u64(0);
    while(b.size()%32)b.append('\0');
    for(float f:{1.f,-2.f,3.f,-4.f,5.f,6.f}){quint32 bits;std::memcpy(&bits,&f,4);u32(bits);}return b;
}
QByteArray atlasControl(int layers,bool denseTail=false){
    QJsonObject header;QByteArray payload;int seq=0;
    auto add=[&](const QString&name,QVector<int> dims){U64 len=1;QJsonArray s;for(int d:dims){s.append(d);len*=d;}int from=payload.size();
       for(U64 i=0;i<len;i++){float v=float(std::sin((i+seq*7)*.23)*.12);quint32 bits;std::memcpy(&bits,&v,4);char bytes[4];qToLittleEndian<quint32>(bits,reinterpret_cast<uchar*>(bytes));payload.append(bytes,4);}
       header[name]=QJsonObject{{"dtype","F32"},{"shape",s},{"data_offsets",QJsonArray{from,payload.size()}}};seq++;
    };
    add("model.embed_tokens.weight",{48,16});for(int l=0;l<layers;l++){
      QString p="model.layers."+QString::number(l)+".";
      add(p+"input_layernorm.weight",{16});add(p+"self_attn.q_proj.weight",{16,16});add(p+"self_attn.k_proj.weight",{8,16});add(p+"self_attn.v_proj.weight",{8,16});add(p+"self_attn.o_proj.weight",{16,16});
      int experts=denseTail&&l==layers-1?40:4;add(p+"mlp.gate.weight",{experts,16});
      for(int x=0;x<experts;x++){auto e=p+"mlp.experts."+QString::number(x)+".";add(e+"gate_proj.weight",{24,16});add(e+"up_proj.weight",{24,16});add(e+"down_proj.weight",{16,24});}
      add(p+"post_attention_layernorm.weight",{16});
    }add("lm_head.weight",{48,16});
    QByteArray j=QJsonDocument(header).toJson(QJsonDocument::Compact),prefix(8,'\0');qToLittleEndian<quint64>(j.size(),reinterpret_cast<uchar*>(prefix.data()));return prefix+j+payload;
}
void verifyRoleTaxonomy(){
    struct C{QString name,role,scope;int layer,expert;};
    const QVector<C> cases{
      {"model.layers.0.post_attention_layernorm.weight","Norm","Language layer",0,-1},{"blk.7.attn_norm.weight","Norm","Language layer",7,-1},
      {"model.layers.8.self_attn.q_norm.weight","Norm","Language layer",8,-1},{"model.layers.8.self_attn.q_proj.weight","Attention","Language layer",8,-1},
      {"model.layers.2.mlp.gate.weight","Router","Language layer",2,-1},{"model.layers.2.mlp.experts.3.gate_proj.weight","Expert","Language layer",2,3},
      {"model.layers.2.mlp.experts.3.gate_proj.weight_scale","Scale","Language layer",2,3},{"model.layers.2.mlp.shared_expert.up_proj.weight","Shared","Language layer",2,-1},
      {"blk.4.ffn_down_exps.weight","Expert","Language layer",4,-1},{"blk.4.ffn_gate_inp.weight","Router","Language layer",4,-1},
      {"model.visual.layers.0.attn.q_proj.weight","Auxiliary","Auxiliary",-1,-1},{"model.layers.0.unrecognized.headroom.weight","Other","Language layer",0,-1},
      {"arbitrary.layers.0.mlp.gate.weight","Other","Non-layer",-1,-1},{"model.embed_tokens.weight","Embedding","Non-layer",-1,-1},
      {"blk.2.ffn_gate_up_exps.weight","Expert","Language layer",2,-1},
      {"blk.2.exp_probs_b.bias","Router","Language layer",2,-1},
      {"blk.2.ffn_gate_inp_shexp.weight","Shared gate","Language layer",2,-1},
      {"model.layers.2.mlp.shared_expert_gate.weight","Shared gate","Language layer",2,-1},
      {"model.layers.2.mlp.experts.7.gate_proj.weight_scale_inv","Scale","Language layer",2,7},
      {"encoder.block.2.layer.1.mlp.router.classifier.weight","Router","Encoder block",2,-1},
      {"decoder.block.2.layer.2.mlp.experts.expert_7.wi.weight","Expert","Decoder block",2,7},
      {"encoder.block.2.layer.0.SelfAttention.relative_attention_bias.weight","Attention","Encoder block",2,-1},
      {"decoder.block.2.layer.1.EncDecAttention.q.weight","Attention","Decoder block",2,-1},
      {"encoder.block.2.layer.1.mlp.not_router.weight","Other","Encoder block",2,-1},
      {"model.layers.0.block_sparse_moe.input_linear.weight","Expert","Language layer",0,-1},
      {"gpt_neox.layers.5.mlp.dense_h_to_4h.weight","Feedforward","Language layer",5,-1},
      {"gpt_neox.layers.3.mlp.dense_4h_to_h.bias","Feedforward","Language layer",3,-1},
      {"gpt_neox.layers.2.attention.query_key_value.weight","Attention","Language layer",2,-1},
      {"gpt_neox.layers.7.attention.dense.bias","Attention","Language layer",7,-1},
      {"gpt_neox.layers.0.input_layernorm.bias","Norm","Language layer",0,-1},
      {"gpt_neox.layers.0.post_attention_layernorm.weight","Norm","Language layer",0,-1},
      {"gpt_neox.embed_in.weight","Embedding","Non-layer",-1,-1},{"embed_out.weight","Output","Non-layer",-1,-1},{"gpt_neox.final_layer_norm.bias","Norm","Non-layer",-1,-1},
      {"gpt_neox.layers.4.mlp.dense_h_to_4h_extra.weight","Other","Language layer",4,-1},
      {"gpt_neox.layers.0.mlp.gate.weight","Other","Language layer",0,-1},
      {"gpt_neox.layers.0.attention.unknown.weight","Other","Language layer",0,-1},
      {"fake_gpt_neox.layers.2.mlp.dense_h_to_4h.weight","Other","Non-layer",-1,-1},
      {"lm_head.weight","Output","Non-layer",-1,-1},{"model.norm.weight","Norm","Non-layer",-1,-1},{"model.layers.4.mlp.down_proj.weight","Feedforward","Language layer",4,-1}};
    for(auto&x:cases){Tensor t;t.name=x.name;classifyTensor(t);assertTest(t.role==x.role&&t.scope==x.scope&&t.layer==x.layer&&t.expert==x.expert,"role taxonomy: "+x.name+" got "+t.role+" "+t.scope);}
}
#include "checks/transfer/transfer-tests.inc"
#include "checks/inspection/numeric-oracle-tests.inc"
#include "checks/transfer/neutral-width-tests.inc"
#include "checks/transfer/exact-fold-tests.inc"
#include "checks/app/workflow-guide-tests.inc"
#include "checks/models/olmoe-tests.inc"
#include "checks/models/olmoe-coverage-tests.inc"
#include "checks/routing/router-tests.inc"
#include "checks/routing/redirect-tests.inc"
#include "checks/inspection/scope-tests.inc"
#include "checks/models/granite-tests.inc"
#include "checks/catalog/evidence-tests.inc"
#include "checks/inspection/tensor-focus-tests.inc"
#include "checks/routing/routed-solver-tests.inc"
#include "checks/inspection/shard-tests.inc"
#include "checks/transfer/materialize-tests.inc"
#include "checks/transfer/probe-tests.inc"
#include "checks/app/action-tests.inc"
#include "checks/catalog/finder-tests.inc"
#include "checks/catalog/catalog-tests.inc"
#include "checks/transfer/interchange-tests.inc"
#include "checks/transfer/interchange-quant-tests.inc"
#include "checks/inspection/quant-lens-tests.inc"
#include "checks/transfer/width-study-tests.inc"
#include "checks/transfer/derived-tests.inc"
#include "checks/transfer/coordinate-tests.inc"
#include "checks/inspection/expert-orbit-tests.inc"
#include "checks/scoring/causal-replay-tests.inc"
#include "checks/scoring/full-score-tests.inc"
#include "checks/scoring/token-contrast-tests.inc"
#include "checks/routing/route-field-tests.inc"
#include "checks/routing/router-factorial-tests.inc"
#include "checks/kimi/kimi-wrapper-factorial-tests.inc"
#include "checks/scoring/foreign-token-tests.inc"
#include "checks/kimi/kimi-wrapper-receiver-tests.inc"
#include "checks/scoring/cohort-tests.inc"
#include "checks/routing/policy-cohort-tests.inc"
#include "checks/app/workspace-scope-tests.inc"
#include "checks/app/welcome-tests.inc"
#include "checks/inspection/canvas-focus-tests.inc"
#include "checks/inspection/hierarchy-tests.inc"
#include "checks/transfer/narrow-tests.inc"
#include "checks/scoring/batch-plan-tests.inc"
#include "checks/kimi/kimi-preflight-tests.inc"
#include "checks/kimi/kimi-block-tests.inc"
#include "checks/kimi/kimi-latent-tests.inc"
#include "checks/kimi/kimi-capsule-tests.inc"
#include "checks/kimi/kimi-residual-tests.inc"
#include "checks/kimi/kimi-budget-tests.inc"
#include "checks/models/qwen36-tests.inc"
#include "checks/kimi/kimi-local-fold-tests.inc"
#include "checks/kimi/kimi-wrapper-tests.inc"
#include "checks/kimi/kimi-mixture-tests.inc"
#include "checks/inspection/linked-atlas-tests.inc"
#include "checks/inspection/scope-deck-tests.inc"
#include "checks/routing/router-bias-tests.inc"
#include "alignment-tests.inc"
#include "checks/inspection/streaming-tests.inc"
void verifyAsyncSampling(QApplication&a,const QString&tmp,const QString&moexPath,const QString&srcPath,const QString&bindingPath){
    // Build a synthetic sharded SafeTensors set whose index JSON is tiny (<< 16 MiB)
    // while shard-01 has a 20 MiB JSON header (previously hashed synchronously on the GUI thread).
    const QString shardDir=QDir(tmp).filePath("async-shard-set");
    assertTest(QDir().mkpath(shardDir),"create async shard test dir");
    QByteArray payload(16,'\0');
    const float vals[4]={1.25f,-2.5f,3.75f,-4.5f};
    for(int i=0;i<4;++i){quint32 bits;std::memcpy(&bits,&vals[i],4);qToLittleEndian<quint32>(bits,reinterpret_cast<uchar*>(payload.data()+i*4));}
    QByteArray bigHeader="{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}";
    bigHeader.append(QByteArray(20*1024*1024,' '));
    bigHeader.append('}');
    QByteArray prefix(8,'\0');qToLittleEndian<quint64>(quint64(bigHeader.size()),reinterpret_cast<uchar*>(prefix.data()));
    const QString shard1Name="model-00001-of-00002.safetensors",shard2Name="model-00002-of-00002.safetensors";
    putNew(QDir(shardDir).filePath(shard1Name),prefix+bigHeader+payload);
    QByteArray payload2(16,'\0');
    const float vals2[4]={9.5f,-8.25f,7.0f,-6.5f};
    for(int i=0;i<4;++i){quint32 bits;std::memcpy(&bits,&vals2[i],4);qToLittleEndian<quint32>(bits,reinterpret_cast<uchar*>(payload2.data()+i*4));}
    QByteArray smallHeader="{\"model.layers.0.self_attn.k_proj.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    QByteArray prefix2(8,'\0');qToLittleEndian<quint64>(quint64(smallHeader.size()),reinterpret_cast<uchar*>(prefix2.data()));
    putNew(QDir(shardDir).filePath(shard2Name),prefix2+smallHeader+payload2);
    const QString indexPath=QDir(shardDir).filePath("model.safetensors.index.json");
    putNew(indexPath,QJsonDocument(QJsonObject{
        {"metadata",QJsonObject{{"total_size",32}}},
        {"weight_map",QJsonObject{
            {"model.layers.0.self_attn.q_proj.weight",shard1Name},
            {"model.layers.0.self_attn.k_proj.weight",shard2Name}
        }}
    }).toJson(QJsonDocument::Compact));

    MainWindow w;w.resize(1280,760);w.show();a.processEvents();
    assertTest(w.openModel(indexPath,false)&&w.model()->shards.size()==2,"open large-header sharded set");
    int bigIdx=-1,smallIdx=-1;
    for(int i=0;i<w.model()->tensors.size();++i){
        if(w.model()->tensors[i].name.endsWith("q_proj.weight"))bigIdx=i;
        if(w.model()->tensors[i].name.endsWith("k_proj.weight"))smallIdx=i;
    }
    assertTest(bigIdx>=0&&smallIdx>=0,"find synthetic sharded tensors");
    QListWidget*rawValues=nullptr;
    for(auto*lw:w.findChildren<QListWidget*>())if(lw->accessibleName()=="First selected tensor values")rawValues=lw;
    assertTest(rawValues!=nullptr,"find rawValues widget");

    // Non-blocking selection on 20 MiB shard header: must return promptly without synchronous hashing.
    QElapsedTimer timer;timer.start();
    w.selectTensor(bigIdx);
    const qint64 selectMs=timer.elapsed();
    qInfo()<<"Async selectTensor (20 MiB shard header) GUI wall time ms:"<<selectMs;
    assertTest(selectMs<50,"selectTensor on 20 MiB shard header must not block GUI thread");
    settleSample(w);
    assertTest(rawValues->count()==4&&rawValues->item(0)->text().contains("1.25"),"settled async sharded sample renders verified values");

    // Rapid selection cancellation: start 20 MiB shard header sample, immediately switch to second tensor.
    w.selectTensor(bigIdx);
    w.selectTensor(smallIdx);
    settleSample(w);
    assertTest(w.selectedTensor()==smallIdx&&rawValues->count()==4&&rawValues->item(0)->text().contains("9.5"),"rapid selectTensor drops stale worker result and renders final tensor");

    // Layer selection cancels pending tensor sample without letting stale sample overwrite layer view.
    w.selectTensor(bigIdx);
    w.selectLayer(w.model()->layers.firstKey());
    settleSample(w);
    assertTest(w.selectedTensor()==-1&&rawValues->count()==0,"selectLayer cancels in-flight tensor sample");

    // Rapid multi-tensor navigation across all 19 tensors of small.safetensors.
    assertTest(w.openModel(srcPath,false),"open small.safetensors for rapid navigation");
    const int lastIdx=w.model()->tensors.size()-1;
    for(int i=0;i<=lastIdx;++i)w.selectTensor(i);
    settleSample(w);
    const auto expectedLast=sample(*w.model(),lastIdx,768);
    assertTest(w.selectedTensor()==lastIdx&&rawValues->count()==qMin(32,expectedLast.values.size()),"rapid multi-tensor navigation settles on final tensor");

    // Benchmark: 20 repeated sample() calls on sharded SafeTensors (20 MiB header) and MOEX v2
    // must reuse verified open metadata with sha256Bytes == 0 and read only the bounded prefix.
    {
        const auto shardedModel=loadModel(indexPath);
        int shardBigIdx=-1;
        for(int i=0;i<shardedModel.tensors.size();++i)if(shardedModel.tensors[i].name.endsWith("q_proj.weight"))shardBigIdx=i;
        assertTest(shardBigIdx>=0&&shardedModel.verifiedMetadata,"loaded sharded model records verified metadata");
        const auto&st=shardedModel.tensors[shardBigIdx];
        const U64 expectedShardPrefix=qMin<U64>(768,st.bytes/U64(st.unitBytes))*U64(st.unitBytes);
        IoMetrics shardMet{};
        setIoMetrics(&shardMet);
        for(int k=0;k<20;++k){
            auto s=sample(shardedModel,shardBigIdx,768);
            assertTest(s.values.size()==4&&!s.rehashed,"cached sharded sample returns exact prefix without rehash");
        }
        setIoMetrics(nullptr);
        assertTest(shardMet.sha256Bytes==0,"20x sharded sample() must produce sha256Bytes == 0");
        assertTest(shardMet.readBytes==20*expectedShardPrefix,"20x sharded sample() must read only bounded prefix bytes");

        const auto moexModelObj=loadModel(moexPath);
        assertTest(moexModelObj.verifiedMetadata&&moexModelObj.verifiedArchiveChunks,"loaded MOEX v2 records verified metadata and chunk state");
        const auto&mt=moexModelObj.tensors[0];
        const U64 expectedMoexPrefix=qMin<U64>(768,mt.bytes/U64(mt.unitBytes))*U64(mt.unitBytes);
        IoMetrics moexMet{};
        setIoMetrics(&moexMet);
        for(int k=0;k<20;++k){
            auto s=sample(moexModelObj,0,768);
            assertTest(!s.values.isEmpty()&&!s.rehashed,"cached MOEX v2 sample returns exact prefix without rehash");
        }
        setIoMetrics(nullptr);
        assertTest(moexMet.sha256Bytes==0,"20x MOEX v2 sample() must produce sha256Bytes == 0");
        assertTest(moexMet.readBytes==20*expectedMoexPrefix,"20x MOEX v2 sample() must read only bounded prefix bytes");
    }

    // Explicit verifySelectedSample() on sharded 20 MiB header must force full cryptographic rehash.
    {
        assertTest(w.openModel(indexPath,false),"reopen sharded set for explicit verifySelectedSample");
        w.selectTensor(bigIdx);
        settleSample(w);
        QPushButton*verifyBtn=nullptr;
        for(auto*btn:w.findChildren<QPushButton*>())if(btn->accessibleName()=="Verify and sample chunk")verifyBtn=btn;
        assertTest(verifyBtn&&verifyBtn->isVisible(),"verifySampleButton_ is visible when a tensor is selected");
        IoMetrics rehashMet{};
        setIoMetrics(&rehashMet);
        w.verifySelectedSample();
        settleJob(w);
        setIoMetrics(nullptr);
        assertTest(rehashMet.sha256Bytes>=20ULL*1024*1024,"verifySelectedSample() on 20 MiB shard header reports non-zero sha256Bytes");
        assertTest(rawValues->count()==4&&!w.model()->stale,"explicit sharded verifySelectedSample preserves valid values");
    }

    // Tamper fail-closed via async worker (changed mtime/size) AND via verifySelectedSample (same-size restored mtime).
    const QString mutated=QDir(tmp).filePath("async-mutated.moex");
    putNew(mutated,readBytes(moexPath));
    assertTest(w.openModel(mutated,false)&&w.model()->verifiedArchive,"open MOEX v2 for async tamper check");
    w.selectTensor(0);
    settleSample(w);
    assertTest(rawValues->count()>0&&!w.model()->stale,"valid MOEX v2 async sample succeeds");
    bool hasVerifiedAtOpenNote=false;
    for(auto*lbl:w.findChildren<QLabel*>())if(lbl->text().contains("verified at open"))hasVerifiedAtOpenNote=true;
    assertTest(hasVerifiedAtOpenNote,"MOEX archive cached-stat sample shows verified at open note");
    {
        IoMetrics moexRehashMet{};
        setIoMetrics(&moexRehashMet);
        w.verifySelectedSample();
        settleJob(w);
        setIoMetrics(nullptr);
        assertTest(moexRehashMet.sha256Bytes>=w.model()->headerBytes+w.model()->tensors[0].bytes,"verifySelectedSample() on MOEX v2 re-hashes header and full chunk");
        bool hasReverifiedNote=false;
        for(auto*lbl:w.findChildren<QLabel*>())if(lbl->text().contains("chunk digest reverified"))hasReverifiedNote=true;
        assertTest(hasReverifiedNote,"explicit MOEX verifySelectedSample shows chunk digest reverified note");
    }
    // External modification (size/mtime change) must fail closed in cached-stat mode and invalidate model.
    {
        QFile mf(mutated);assertTest(mf.open(QIODevice::ReadWrite),"open MOEX copy for mtime tamper");
        const QDateTime nextTime=mf.fileTime(QFileDevice::FileModificationTime).addSecs(5);
        const U64 off=w.model()->tensors[0].offset;
        assertTest(mf.seek(qint64(off)),"seek MOEX chunk");
        QByteArray b=mf.read(1);b[0]=char(b[0]^1);
        assertTest(mf.seek(qint64(off))&&mf.write(b)==1&&mf.flush(),"mutate MOEX chunk byte");
        mf.setFileTime(nextTime,QFileDevice::FileModificationTime);mf.close();
        w.selectTensor(0);
        settleSample(w);
        assertTest(w.model()->stale&&!w.model()->verifiedArchive&&!w.model()->verifiedMetadata&&rawValues->count()==0,"tampered MOEX fails closed through cached-stat async sample worker");
    }
    // Same-size mutation with restored mtime must fail closed through explicit verifySelectedSample().
    {
        const QString mutatedSameMtime=QDir(tmp).filePath("async-mutated-restored-mtime.moex");
        putNew(mutatedSameMtime,readBytes(moexPath));
        assertTest(w.openModel(mutatedSameMtime,false)&&w.model()->verifiedArchive,"open MOEX v2 for restored-mtime tamper check");
        w.selectTensor(0);
        settleSample(w);
        QFile mf(mutatedSameMtime);assertTest(mf.open(QIODevice::ReadWrite),"open MOEX copy for restored-mtime tamper");
        const QDateTime oldTime=mf.fileTime(QFileDevice::FileModificationTime);
        const U64 off=w.model()->tensors[0].offset;
        assertTest(mf.seek(qint64(off)),"seek MOEX chunk");
        QByteArray b=mf.read(1);b[0]=char(b[0]^1);
        assertTest(mf.seek(qint64(off))&&mf.write(b)==1&&mf.flush(),"mutate MOEX chunk byte");
        mf.setFileTime(oldTime,QFileDevice::FileModificationTime);mf.close();
        w.verifySelectedSample();
        settleJob(w);
        assertTest(w.model()->stale&&!w.model()->verifiedArchive&&!w.model()->verifiedMetadata&&rawValues->count()==0,"same-size restored-mtime tampered MOEX fails closed through verifySelectedSample()");
    }
    // Checkpoint modification after loadModel() must fail closed in cached-stat sample() and clear cached state.
    {
        const QString ckptCopy=QDir(tmp).filePath("mutated-checkpoint.safetensors");
        putNew(ckptCopy,readBytes(srcPath));
        auto ckptModel=loadModel(ckptCopy);
        assertTest(ckptModel.verifiedMetadata,"checkpoint records verified metadata at open");
        QFile cf(ckptCopy);assertTest(cf.open(QIODevice::Append)&&cf.write("x")==1,"append byte to checkpoint");cf.close();
        bool rejected=false;
        try{sample(ckptModel,0);}catch(const Error&){rejected=true;}
        assertTest(rejected&&!ckptModel.verifiedMetadata,"modified checkpoint fails closed and clears cached verification state");
    }

    // Async openBindingAsync() and saveArchiveAsync() execute via runJob() and update UI state; cancellation aborts cleanly.
    {
        assertTest(w.openModel(srcPath,false),"open small.safetensors for async binding/export tests");
        bool bindDone=false,bindOk=false;
        IoMetrics bindMet{};
        setIoMetrics(&bindMet);
        w.openBindingAsync(bindingPath,false,[&](bool ok){bindOk=ok;bindDone=true;});
        settleJob(w);
        setIoMetrics(nullptr);
        assertTest(bindDone&&bindOk&&bindMet.sha256Bytes==w.model()->fileBytes,"openBindingAsync hashes checkpoint on worker job and invokes completion");
        QPushButton*exportBtn=nullptr;
        for(auto*btn:w.findChildren<QPushButton*>())if(btn->text()=="Export expert .moex")exportBtn=btn;
        assertTest(exportBtn&&exportBtn->isEnabled(),"openBindingAsync enables export action on completion");

        const QString asyncExport=QDir(tmp).filePath("async-export.moex");
        bool exportDone=false,exportOk=false;
        IoMetrics exportMet{};
        setIoMetrics(&exportMet);
        w.saveArchiveAsync(asyncExport,0,false,[&](bool ok){exportOk=ok;exportDone=true;});
        settleJob(w);
        setIoMetrics(nullptr);
        assertTest(exportDone&&exportOk&&exportMet.sha256Bytes>0&&readBytes(asyncExport)==readBytes(moexPath),"saveArchiveAsync exports byte-identical MOEX v2 on worker job");

        // Cancellation via QProgressDialog on a large synthetic checkpoint aborts cleanly without writing output.
        const QString cancelCkpt=QDir(tmp).filePath("cancel-bind.safetensors");
        putNew(cancelCkpt,prefix+bigHeader+payload);
        assertTest(w.openModel(cancelCkpt,false),"open 20 MiB synthetic checkpoint for async cancel test");
        bool cancelDone=false,cancelOk=true;
        w.openBindingAsync(bindingPath,false,[&](bool ok){cancelOk=ok;cancelDone=true;});
        auto*prog=w.findChild<QProgressDialog*>();
        assertTest(prog!=nullptr,"openBindingAsync creates cancellable QProgressDialog");
        prog->cancel();
        settleJob(w);
        assertTest(cancelDone&&!cancelOk,"cancelling QProgressDialog aborts openBindingAsync cleanly");
    }

    // Teardown while a 20 MiB shard header sample is in flight must cancel and exit cleanly.
    {
        MainWindow ephemeral;
        assertTest(ephemeral.openModel(indexPath,false),"open large shard set in ephemeral window");
        ephemeral.selectTensor(bigIdx);
        ephemeral.close();
    }
}
int selfTest(QApplication&a,const QString&fixtures,const QString&proof){
    verifyRoleTaxonomy();
    QDir fd(fixtures);assertTest(fd.exists(),"fixture directory missing");assertTest(QDir().mkpath(proof),"proof directory");
    QTemporaryDir tmp(QDir(proof).filePath(".test-XXXXXX"));assertTest(tmp.isValid(),"temporary tests");
    verifyBasisAlignment(tmp.path());
    verifyCoordinateProjection(a,fd,tmp.path(),proof);verifyShardCutaway(a,fd,proof);verifyExportOnlyProfile(fd,tmp.path());verifyTransfer(fd,tmp.path(),proof);
    verifyNumericMatrix(fd,tmp.path());
    verifyNeutralWidth(fd,tmp.path(),proof);verifyExactFolds(fd,tmp.path(),proof);
    verifyRouterCore(fd,tmp.path(),proof);verifyRedirectCore(fd,tmp.path());
    verifyGraniteFused(fd,tmp.path());
    verifyRouterBias(a,proof);verifyKimiGuards(tmp.path());verifyKimiBlockControls(a,proof);verifyKimiLatentView(a,proof);verifyKimiV4SyntheticGuards(tmp.path());verifyKimiCapsuleCompactReceipt(a,proof);verifyKimiResidualView(a,proof);verifyKimiBudgetView(a,proof);verifyQwen36Controls(a,fd,proof);verifyKimiLocalFold(a,tmp.path(),proof);verifyKimiWrapperSyntheticGuards(tmp.path());verifyKimiWrapperView(a,proof);verifyKimiMixtureSyntheticGuards(tmp.path());verifyKimiMixtureView(a,proof);verifyForwardScheduling();verifyFullScoreUI(a,proof);verifyTokenContrastUi(a,proof);verifyRouteField(a,proof);verifyRouterFactorialUi(a,proof);verifyKimiWrapperFactorialUI(a,fd,proof);verifyPolicyCohortUi(a,proof);verifyWorkspaceScope(a,fd,proof);verifyWelcomeWorkspace(a,fd,proof);verifyCanvasFocus(a,fd.filePath("small.safetensors"),proof);verifyForeignTokenTrial(a,fd,proof);verifyKimiWrapperReceiverControls(a,fd,proof);verifyPreregisteredCohort(a,fd,proof);verifyCausalReplay(a,proof);verifyExpertOrbit(a,fd,proof);verifyRoutedMath(a,proof);verifyFocusRanks(a,tmp.path(),proof);verifyEvidence(a,tmp.path(),proof);verifyCatalog(a,tmp.path(),proof);
    auto src=fd.filePath("small.safetensors"),binding=fd.filePath("small.binding.json"),expected=fd.filePath("small-e0.moex");
    auto shardIndex=verifyShardedSet(src,tmp.path());verifyMaterialization(shardIndex,src,tmp.path());verifySinglePassStreaming(tmp.path());
    verifyWorkflowGuide(a,proof);auto m=loadModel(src);verifyBinaryEdit(m,tmp.path());verifyLinkedAtlas(a,m,proof);verifyScopeDeckLayout(a,proof);assertTest(m.tensors.size()==19&&m.layers.contains(0),"fixture header");assertTest(m.format=="SafeTensors"&&m.fileBytes==5600,"format and exact size");
    auto b=readBinding(binding);assertTest(hashFile(src)==b.sha,"binding hash matches");QString exportPath=tmp.filePath("split.moex");auto e=exportExpertMoex(m,b,0,exportPath);assertTest(e.chunks==3,"three exact chunks");
    assertTest(readBytes(exportPath)==readBytes(expected),"native export byte-identical to WeightLab fixture");
    verifyWidthStudy(a,exportPath,tmp.path(),proof);verifyQuantInterchange(tmp.path(),exportPath);verifyQuantLens(a,QDir(tmp.path()).filePath("quant-narrow.moex"),exportPath,proof);verifyInterchange(a,exportPath,tmp.path(),proof);verifyProbes(a,exportPath,tmp.path(),proof);auto em=loadModel(exportPath);assertTest(em.verifiedArchive&&em.tensors.size()==3,"MOEX readback");
    auto rm=loadModel(fd.filePath("repacked.safetensors"));auto rb=readBinding(fd.filePath("repacked.binding.json"));auto re=exportExpertMoex(rm,rb,0,tmp.filePath("stacked.moex"));assertTest(re.chunks==3,"stacked export");auto rr=loadModel(re.path);assertTest(rr.verifiedArchive&&rr.tensors.size()==3,"stacked archive verified");
    for(int i=0;i<3;i++)assertTest(em.archiveManifest["chunks"].toArray()[i].toObject()["sha256"]==rr.archiveManifest["chunks"].toArray()[i].toObject()["sha256"],"stacked byte parity");
    auto ggPath=tmp.filePath("fixture.gguf");putNew(ggPath,smallGguf());auto gm=loadModel(ggPath);assertTest(gm.tensors.size()==1&&gm.tensors[0].shape==QVector<U64>{3,2},"GGUF axes");auto sv=sample(gm,0);assertTest(sv.values.size()==6&&sv.values[1]==-2&&sv.values[5]==6,"GGUF scalar values");
    QByteArray tamper=readBytes(exportPath);tamper[tamper.size()-1]=char(tamper.back()^1);auto bad=tmp.filePath("tampered.moex");putNew(bad,tamper);bool reject=false;try{loadModel(bad);}catch(...){reject=true;}assertTest(reject,"tampered MOEX failed closed");
    // Regression #2: same-length external mutation with timestamp restored; full rehash cannot leak changed data.
    auto mutation=tmp.filePath("mutated-after-open.moex");putNew(mutation,readBytes(exportPath));auto was=loadModel(mutation);QFile mf(mutation);assertTest(mf.open(QIODevice::ReadWrite),"mutation fixture open");
    QDateTime oldTime=mf.fileTime(QFileDevice::FileModificationTime);assertTest(mf.seek(qint64(was.tensors[0].offset)),"seek sample");auto byte=mf.read(1);byte[0]=char(byte[0]^1);assertTest(mf.seek(qint64(was.tensors[0].offset))&&mf.write(byte)==1&&mf.flush(),"test mutation");mf.setFileTime(oldTime,QFileDevice::FileModificationTime);mf.close();
    reject=false;try{sample(was,0,768,{},SampleVerifyMode::FullRehash);}catch(...){reject=true;}assertTest(reject,"same-size changed MOEX never serves a stale verified sample");
    QString canceled=tmp.filePath("canceled.moex");reject=false;try{exportExpertMoex(m,b,0,canceled,[](const QString&,U64,U64){return false;});}catch(...){reject=true;}assertTest(reject&&!QFileInfo::exists(canceled),"cancel before export never creates output");
    bool touched=false;reject=false;try{exportExpertMoex(m,b,0,exportPath,[&](const QString&,U64,U64){touched=true;return true;});}catch(...){reject=true;}assertTest(reject&&!touched,"existing export destination refused before source hash");
    // Simulate a second producer finishing just before publication. Existing data
    // must survive and the owned staging file must be cleaned up on failure.
    QString contested=tmp.filePath("late-arrival.moex");reject=false;
    try{exportExpertMoex(m,b,0,contested,[&](const QString&stage,U64,U64){
        if(stage=="Committing new archive")putNew(contested,"other producer");
        return true;
    });}catch(...){reject=true;}
    assertTest(reject&&readBytes(contested)=="other producer","late destination survives no-replace commit");
    assertTest(QDir(tmp.path()).entryList({"*.weightlab-stage-*"},QDir::Files|QDir::Hidden).isEmpty(),"staging files cleaned on refusal");
    reject=false;try{exportExpertMoex(m,b,99,tmp.filePath("out-of-range.moex"));}catch(...){reject=true;}assertTest(reject,"out of range expert fails closed");
    QByteArray raw=readBytes(src);raw[raw.size()-1]=char(raw.back()^1);auto changed=tmp.filePath("changed.safetensors");putNew(changed,raw);reject=false;try{auto changedModel=loadModel(changed);exportExpertMoex(changedModel,b,0,tmp.filePath("bad-binding.moex"));}catch(...){reject=true;}assertTest(reject,"mismatched binding fails closed");
    auto truncated=tmp.filePath("truncated.safetensors");putNew(truncated,raw.left(80));reject=false;try{loadModel(truncated);}catch(...){reject=true;}assertTest(reject,"truncated checkpoint fails closed");
    QByteArray dup="{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";QByteArray dh(8,'\0');qToLittleEndian<quint64>(dup.size(),reinterpret_cast<uchar*>(dh.data()));auto duplicate=tmp.filePath("duplicate.safetensors");putNew(duplicate,dh+dup+QByteArray(4,'\0'));reject=false;try{loadModel(duplicate);}catch(...){reject=true;}assertTest(reject,"duplicate JSON keys refused");
    MainWindow w;w.show();w.resize(1440,910);a.processEvents();screenshot(w,proof,"01-empty.png");verifyActionPicker(w,"combine shards","Combine local shards",false,false);verifyActionPicker(w,"compare routed Granite responses","Compare routed Granite responses",false,false);
    assertTest(w.openModel(shardIndex,false)&&w.model()->shards.size()==2,"actual UI opens shard set");w.setFixtureBadge(true);w.setMode(ViewMode::Layer);w.selectTensor(0);screenshot(w,proof,"17-local-shard-set.png");
    verifyActionPicker(w,"combine shards","Combine local shards",true,false);verifyMaterializeReview(w,a,proof);assertTest(!w.openBinding(binding,false),"single-file binding cannot authorize sharded editing");
    assertTest(w.openModel(src,false),"UI open fixture");w.setFixtureBadge(true);assertTest(w.model()->tensors.size()==19,"UI exact tensor count");
    verifyTensorFocus(a,w,proof);w.setMode(ViewMode::Stack);screenshot(w,proof,"02-stack.png");assertTest(w.viewport()->visibleBoxCount()>0,"stack rendered actual boxes");
    w.setMode(ViewMode::Exploded);screenshot(w,proof,"03-exploded.png");assertTest(w.viewport()->viewMode()==ViewMode::Exploded,"exploded view state");
    w.selectLayer(0);w.setMode(ViewMode::Layer);w.selectTensor(3);screenshot(w,proof,"04-layer-inspector.png");assertTest(w.viewport()->visibleBoxCount()==19&&w.selectedTensor()==3,"tensor selection and layer layout");
    auto oldYaw=w.viewport()->yaw();QMouseEvent press(QEvent::MouseButtonPress,QPointF(300,170),Qt::LeftButton,Qt::LeftButton,Qt::NoModifier);QApplication::sendEvent(w.viewport(),&press);QMouseEvent move(QEvent::MouseMove,QPointF(365,200),Qt::NoButton,Qt::LeftButton,Qt::NoModifier);QApplication::sendEvent(w.viewport(),&move);QMouseEvent release(QEvent::MouseButtonRelease,QPointF(365,200),Qt::LeftButton,Qt::NoButton,Qt::NoModifier);QApplication::sendEvent(w.viewport(),&release);assertTest(std::abs(w.viewport()->yaw()-oldYaw)>.05,"mouse orbits geometry");screenshot(w,proof,"05-orbit.png");
    QKeyEvent reset(QEvent::KeyPress,Qt::Key_R,Qt::NoModifier);QApplication::sendEvent(w.viewport(),&reset);assertTest(std::abs(w.viewport()->yaw()+.65)<.001,"keyboard resets orbit");
    w.search()->setText("gate_proj");assertTest(w.tree()->topLevelItemCount()==1&&w.tree()->topLevelItem(0)->childCount()==6,"search filters actual tensor names");w.search()->clear();
    assertTest(w.openBinding(binding,false),"UI bind");auto uiExport=tmp.filePath("ui-export.moex");assertTest(w.saveArchive(uiExport,0,false),"UI export");assertTest(readBytes(uiExport)==readBytes(expected),"UI export parity");screenshot(w,proof,"06-export-ready.png");
    assertTest(!w.openModel(bad,false)&&w.model()->filename=="small.safetensors","bad open preserves existing checkpoint");assertTest(w.openModel(expected,false),"UI verified archive");w.setFixtureBadge(true);w.setMode(ViewMode::Layer);w.selectTensor(0);screenshot(w,proof,"07-moex-verified.png");
    assertTest(w.openModel(ggPath,false),"UI GGUF open");w.setFixtureBadge(true);w.setMode(ViewMode::Layer);w.selectTensor(0);screenshot(w,proof,"08-gguf.png");
    w.resize(1100,730);a.processEvents();screenshot(w,proof,"09-compact.png");assertTest(w.inspectorNoOverlap(),"compact 1100x730 ordered inspector layout");
    w.resize(1024,768);a.processEvents();screenshot(w,proof,"10-compact-1024.png");assertTest(w.inspectorNoOverlap(),"compact 1024x768 ordered inspector layout");
    QString atlas=tmp.filePath("atlas-control.safetensors");putNew(atlas,atlasControl(16,true));bool asyncOk=false,asyncFinished=false;QEventLoop loop;QTimer timeout;timeout.setSingleShot(true);QObject::connect(&timeout,&QTimer::timeout,&loop,&QEventLoop::quit);timeout.start(10000);w.openModelAsync(atlas,[&](bool ok){asyncOk=ok;asyncFinished=true;loop.quit();});loop.exec();assertTest(asyncOk&&asyncFinished,"actual asynchronous UI open ended");
    w.setFixtureBadge(true);w.resize(1440,910);w.setMode(ViewMode::Stack);screenshot(w,proof,"11-multilayer-stack.png");assertTest(w.model()->layers.contains(15)&&w.viewport()->visibleBoxCount()>20,"multilayer data-derived topology");assertTest(w.model()->layerStats[0].roleCounts["Attention"]==4&&w.model()->layerStats[0].roleCounts["Norm"]==2,"actual atlas roles use norm precedence");int assigned=0;for(auto n:w.model()->roleCounts)assigned+=n;assertTest(assigned==w.model()->tensors.size()&&w.model()->roleCounts.contains("Embedding")&&w.model()->roleCounts.contains("Output"),"all actual descriptors assigned to one role including Other");
    const int stackRoleBoxes=w.viewport()->visibleBoxCount();
    w.setMode(ViewMode::Exploded);screenshot(w,proof,"12-multilayer-exploded.png");
    auto*spread=w.findChild<QSlider*>("atlasSpread");assertTest(spread&&spread->isVisible()&&w.viewport()->visibleBoxCount()==stackRoleBoxes,"same actual stored role groups in exploded layout");
    auto*v=w.viewport();auto center=v->rect().center();QWheelEvent far(center,v->mapToGlobal(center),QPoint(),QPoint(0,1800),Qt::NoButton,Qt::NoModifier,Qt::NoScrollPhase,false);QApplication::sendEvent(v,&far);a.processEvents();v->repaint();
    w.selectLayer(15);int chosen=w.selectedLayer();for(int y:{0,32,68,v->height()-1})for(int x:{0,v->width()/2,v->width()-1}){
        QPoint pt(x,y);QMouseEvent move(QEvent::MouseMove,pt,Qt::NoButton,Qt::NoButton,Qt::NoModifier);QApplication::sendEvent(v,&move);
        assertTest(v->cursor().shape()!=Qt::PointingHandCursor,"masked areas cannot hover invisible geometry");
        QMouseEvent hit(QEvent::MouseButtonPress,pt,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier),release(QEvent::MouseButtonRelease,pt,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);
        QApplication::sendEvent(v,&hit);QApplication::sendEvent(v,&release);assertTest(w.selectedLayer()==chosen,"masked click does not select hidden layer");}
    v->resetCamera();a.processEvents();
    const auto defaultImage=w.viewport()->grab().toImage();spread->setFocus();QKeyEvent sepKey(QEvent::KeyPress,Qt::Key_Right,Qt::NoModifier);QApplication::sendEvent(spread,&sepKey);a.processEvents();
    assertTest(spread->value()==60&&w.viewport()->separation()==60,"native keyboard changes actual separation");
    spread->setValue(100);a.processEvents();assertTest(w.viewport()->grab().toImage()!=defaultImage&&w.viewport()->visibleBoxCount()==stackRoleBoxes,"spacing moves real geometry without changing model identities");
    spread->setValue(58);w.setMode(ViewMode::Layer);assertTest(!spread->isVisible(),"mode-specific spread control hides outside exploded view");const auto ids=w.model()->layers[15];assertTest(ids.size()>96,"dense final layer fixture");int last=ids.last();w.selectTensor(last);screenshot(w,proof,"13-paged-layer-selected.png");assertTest(w.viewport()->visibleTensor(last),"selected tensor beyond 96 remains visible");
    QPushButton *prev=nullptr,*next=nullptr;for(auto*btn:w.findChildren<QPushButton*>()){
        if(btn->accessibleName()=="Previous layer tensor page")prev=btn;
        if(btn->accessibleName()=="Next layer tensor page")next=btn;
    }
    assertTest(prev&&next&&prev->isVisible()&&prev->isEnabled()&&!next->isEnabled(),"page controls available at last page");
    prev->click();a.processEvents();w.viewport()->repaint();
    assertTest(w.selectedTensor()==ids.first()&&w.viewport()->visibleTensor(ids.first())&&!prev->isEnabled()&&next->isEnabled(),"previous page real button selects visible first tensor");
    next->click();a.processEvents();w.viewport()->repaint();
    assertTest(w.selectedTensor()==ids[96]&&w.viewport()->visibleTensor(ids[96])&&prev->isEnabled()&&!next->isEnabled(),"next page real button selects visible first tensor");
    w.resize(1100,730);a.processEvents();screenshot(w,proof,"14-dense-compact.png");assertTest(w.inspectorNoOverlap(),"dense inspector no overlap");
    w.resize(1092,560);a.processEvents();w.viewport()->repaint();
    assertTest(w.size()==QSize(1092,560)&&w.viewport()->height()>=210&&w.inspectorNoOverlap(),"1092x560 logical short desktop fits without clipping");
    QScrollArea*sc=nullptr;for(auto*area:w.findChildren<QScrollArea*>())if(area->accessibleName()=="Scrollable selection inspector")sc=area;QPushButton*transfer=nullptr;
    for(auto*btn:w.findChildren<QPushButton*>())if(btn->accessibleName()=="Compare incoming expert")transfer=btn;
    assertTest(sc&&transfer&&sc->verticalScrollBar()->maximum()>0,"short inspector offers remaining controls by scroll");
    sc->verticalScrollBar()->triggerAction(QAbstractSlider::SliderToMaximum);a.processEvents();
    auto rel=transfer->mapTo(sc->viewport(),QPoint(0,0));qInfo()<<"Short desktop scroll geometry"<<w.size()<<sc->viewport()->size()<<sc->widget()->size()<<rel<<transfer->size()<<sc->verticalScrollBar()->value()<<sc->verticalScrollBar()->maximum();assertTest(sc->viewport()->rect().contains(QRect(rel,transfer->size())),"last expert action is fully reachable");
    auto shortProof=w.grab();assertTest(!shortProof.isNull()&&shortProof.save(QDir(proof).filePath("16-short-screen.png")),"short logical work-area capture");
    assertTest(w.openModel(src,false)&&w.openBinding(binding,false),"short screen bound target");a.processEvents();
    verifyActionPicker(w,"redirect traffic","Redirect router traffic only",true,false,proof);verifyActionPicker(w,"exploded banks","Exploded role banks",true,true);assertTest(w.viewport()->viewMode()==ViewMode::Exploded,"invoked atlas action preserves bound file and switches actual mode");verifyPickerKeys(w);verifyRouterUi(w,proof);verifyRedirectReview(w,proof);
    w.activateWindow();a.processEvents();sc->ensureWidgetVisible(transfer);transfer->setFocus(Qt::TabFocusReason);a.processEvents();
    auto*realOpen=w.findChild<QPushButton*>("primary");
    qInfo()<<"Short-screen input check"<<bool(realOpen)<<(realOpen&&realOpen->isEnabled())<<transfer->isEnabled()<<transfer->hasFocus()<<transfer->mapTo(sc->viewport(),QPoint())<<transfer->size()<<sc->viewport()->rect();
    assertTest(realOpen&&realOpen->isEnabled()&&transfer->isEnabled()&&transfer->hasFocus()&&
        sc->viewport()->rect().contains(QRect(transfer->mapTo(sc->viewport(),QPoint()),transfer->size())),
        "available transfer action is keyboard-focusable and entirely inside short viewport");
    verifyNarrowLayout(w,a,sc,transfer,proof);
    sc->verticalScrollBar()->setValue(0);w.resize(1440,910);a.processEvents();assertTest(w.viewport()->minimumHeight()==280,"full-size layout restores");
    assertTest(w.openModel(expected,false),"UI verified archive reopen");w.setFixtureBadge(true);w.selectTensor(0);assertTest(w.model()->verifiedArchive,"verified at open badge");
    verifyHierarchyPages(a,w,tmp.path(),proof);
    verifyScopes(w,a,tmp.path(),proof);
    verifyAsyncSampling(a,tmp.path(),expected,src,binding);
    assertTest(hashFile(src)==b.sha,"original unchanged");
    std::cout<<"PASS native core: SafeTensors, GGUF, exact MOEX v2 split/stacked, byte-identical reference, checksum, tamper, same-size mutation, cancellation, duplicate JSON, wrong binding, no overwrite, unchanged source.\n";
    std::cout<<"PASS UI: actual offscreen Qt widget rendering, stack/exploded/layer, selection, search, orbit, reset, binding, export, corrupt open preservation, MOEX/GGUF, compact non-overlap, selected page beyond 96, asynchronous file opening, explicit role taxonomy, complete role counts and page navigation.\n";
    std::cout<<"Rendered proof from bundled SYNTHETIC fixture only, not trained checkpoint or inference. Native runtime: "<<QSysInfo::prettyProductName().toStdString()<<".\n";
    return 0;
}
}
int main(int argc,char**argv){
  const QByteArray first=argc>1?QByteArray(argv[1]):QByteArray();
  if(first=="--workflow-guide"||first=="--help"||first=="-h"||first=="--version"||first=="-v"){
    QCoreApplication cli(argc,argv);const auto args=cli.arguments();
    if(first=="--version"||first=="-v"){if(args.size()!=2)return 2;std::cout<<"WeightLab Studio 0.4.0\n";return 0;}
    if(args.size()==2){std::cout<<workflowHelp().toStdString()<<'\n';return 0;}
    if(args.size()==3&&first=="--workflow-guide"&&args[2]=="--json"){std::cout<<QJsonDocument(workflowDirectory()).toJson().toStdString();return 0;}
    if(args.size()==3){for(auto v:workflowDirectory()["workflows"].toArray())if(v.toObject()["command"]==args[2]){std::cout<<workflowDescription(v.toObject()).toStdString()<<'\n';return 0;}}
    std::cerr<<"Use --help [EXACT_COMMAND] or --workflow-guide --json.\n";return 2;
  }
  if(argc>=2&&QByteArray(argv[1])=="--foreign-router-factorial"){QCoreApplication c(argc,argv);auto a=c.arguments();if((a.size()!=6&&a.size()!=7)||(a.size()==7&&a[6]!="--full-logits")){std::cerr<<"Usage: --foreign-router-factorial BASE_INDEX OLMOE_L12_E0.moex ID,ID,... OFFSET [--full-logits]\n";return 2;}try{auto r=studyRouterFactorial(a[2],a[3],parseReplayTokens(a[4]),checkedRouterBias(a[5]),a.size()==7);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).constData()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--inspect-qwen36-source"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3){std::cerr<<"Usage: --inspect-qwen36-source EVIDENCE_DIRECTORY\n";return 2;}try{std::cout<<QJsonDocument(inspectQwen36Source(a[2])).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-qwen36-source"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3&&a.size()!=4){std::cerr<<"Usage: --probe-qwen36-source EVIDENCE_DIRECTORY [VECTORS.json]\n";return 2;}try{std::cout<<QJsonDocument(probeQwen36Source(a[2],a.value(3))).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--study-kimi-qwen36-budget"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=8&&a.size()!=9){std::cerr<<"Usage: --study-kimi-qwen36-budget CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIRECTORY [VECTORS.json]\n";return 2;}try{auto r=studyKimiQwen36Budget(a[2],a[3],a[4],a[5],a[6],a[7],a.value(8));std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--align-expert"){
    QCoreApplication c(argc,argv);auto a=c.arguments();
    if(a.size()<6){std::cerr<<"Usage: weightlab-studio --align-expert SOURCE TARGET OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--dtype BF16|F16|F32] [--probes VECTORS.json]\n";return 2;}
    try{
      QString mode="whitened-ridge",activations,dtype,probes;double lambda=1e-2;int maxRank=0;
      for(int i=6;i<a.size();i+=2){
        require(i+1<a.size(),"Missing value for option "+a[i]);
        if(a[i]=="--mode")mode=a[i+1];
        else if(a[i]=="--activations")activations=a[i+1];
        else if(a[i]=="--lambda"){bool ok=false;lambda=a[i+1].toDouble(&ok);require(ok,"Invalid --lambda value");}
        else if(a[i]=="--max-rank"){bool ok=false;maxRank=a[i+1].toInt(&ok);require(ok&&maxRank>=0,"Invalid --max-rank value");}
        else if(a[i]=="--dtype")dtype=a[i+1];
        else if(a[i]=="--probes")probes=a[i+1];
        else throw Error("Unknown option for --align-expert: "+a[i]);
      }
      auto r=alignExpertOffline(a[2],a[3],a[4],a[5],mode,activations,lambda,maxRank,dtype,probes);
      std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--align-kimi-qwen36"){
    QCoreApplication c(argc,argv);auto a=c.arguments();
    if(a.size()<10){std::cerr<<"Usage: weightlab-studio --align-kimi-qwen36 CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIR OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--probes VECTORS.json]\n";return 2;}
    try{
      QString mode="whitened-ridge",activations,probes;double lambda=1e-2;int maxRank=0;
      for(int i=10;i<a.size();i+=2){
        require(i+1<a.size(),"Missing value for option "+a[i]);
        if(a[i]=="--mode")mode=a[i+1];
        else if(a[i]=="--activations")activations=a[i+1];
        else if(a[i]=="--lambda"){bool ok=false;lambda=a[i+1].toDouble(&ok);require(ok,"Invalid --lambda value");}
        else if(a[i]=="--max-rank"){bool ok=false;maxRank=a[i+1].toInt(&ok);require(ok&&maxRank>=0,"Invalid --max-rank value");}
        else if(a[i]=="--probes")probes=a[i+1];
        else throw Error("Unknown option for --align-kimi-qwen36: "+a[i]);
      }
      auto r=alignKimiQwen36Offline(a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],mode,activations,lambda,maxRank,probes);
      std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--capture-target-activations"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=6){std::cerr<<"Usage: --capture-target-activations TARGET.safetensors LAYER DATASET.json NEW_ACTIVATIONS.json\n";return 2;}try{bool ok=false;int layer=a[3].toInt(&ok);require(ok&&layer>=0,"Expected nonnegative integer layer");auto r=captureTargetActivations(a[2],layer,a[4],a[5]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--fold-kimi-local-swiglu"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=13&&a.size()!=14){std::cerr<<"Usage: --fold-kimi-local-swiglu CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin TARGET.safetensors LAYER SLOT ACTIVATIONS.json MAX_REL_L2 prefix|spread [NEW_STAGED.safetensors]\n";return 2;}try{bool okL=false,okS=false,okT=false;int layer=a[8].toInt(&okL),slot=a[9].toInt(&okS);double thresh=a[11].toDouble(&okT);require(okL&&okS&&okT&&(a[12]=="prefix"||a[12]=="spread"),"Expected integer layer/slot, numeric MAX_REL_L2, and prefix|spread");auto r=foldKimiLocalSwiGLU(a[2],a[3],a[4],a[5],a[6],a[7],layer,slot,a[10],thresh,a[12]=="spread",a.value(13));std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return r["canStage"].toBool()?0:3;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--kimi-wrapper-factorial"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=12&&!(a.size()==13&&a[12]=="--full-logits")){std::cerr<<"Usage: --kimi-wrapper-factorial GRANITE_BASE_INDEX PREFIX.moex SPREAD.moex CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin ID,ID,... OFFSET [--full-logits]\n";return 2;}try{auto ids=parseReplayTokens(a[10]);auto r=studyKimiWrapperFactorial(a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],ids,checkedRouterBias(a[11]),a.size()==13);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--kimi-wrapper-receiver"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=11&&!(a.size()==12&&a[11]=="--full-logits")){std::cerr<<"Usage: --kimi-wrapper-receiver GRANITE_BASE_INDEX PREFIX.moex SPREAD.moex CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin ID,ID,... [--full-logits]\n";return 2;}try{auto ids=parseReplayTokens(a[10]);auto r=studyKimiWrapperReceiver(a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],ids,a.size()==12);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--export-kimi-mixture"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=10){std::cerr<<"Usage: --export-kimi-mixture V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin NEW.moex\n";return 2;}try{auto r=exportKimiMixture(a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--inspect-kimi-mixture"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3){std::cerr<<"Usage: --inspect-kimi-mixture V6.moex\n";return 2;}try{auto r=inspectKimiMixture(a[2]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--verify-kimi-mixture"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=10){std::cerr<<"Usage: --verify-kimi-mixture V6.moex V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin\n";return 2;}try{auto r=verifyKimiMixture(a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-kimi-mixture"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=5&&a.size()!=6){std::cerr<<"Usage: --probe-kimi-mixture V6.moex COEFF_E0 COEFF_E1 [VECTORS.json]\n";return 2;}try{bool p=false,q=false;const double x=a[3].toDouble(&p),y=a[4].toDouble(&q);require(p&&q,"Use explicit numeric coefficients");auto r=probeKimiMixture(a[2],x,y,a.size()==6?a[5]:QString{});std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--export-kimi-wrapper"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=10){std::cerr<<"Usage: --export-kimi-wrapper CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin WIDTH prefix|spread NEW.moex\n";return 2;}try{bool ok=false;int h=a[7].toInt(&ok);require(ok&&(a[8]=="prefix"||a[8]=="spread"),"Use positive integer width and prefix|spread");auto r=exportKimiWrapper(a[2],a[3],a[4],a[5],a[6],h,a[8]=="spread",a[9]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--inspect-kimi-wrapper"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3){std::cerr<<"Usage: --inspect-kimi-wrapper WRAPPER.moex\n";return 2;}try{std::cout<<QJsonDocument(inspectKimiWrapper(a[2])).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--verify-kimi-wrapper"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=8){std::cerr<<"Usage: --verify-kimi-wrapper WRAPPER.moex CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin\n";return 2;}try{auto r=verifyKimiWrapper(a[2],a[3],a[4],a[5],a[6],a[7]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-kimi-wrapper"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3&&a.size()!=4){std::cerr<<"Usage: --probe-kimi-wrapper WRAPPER.moex [VECTORS.json]\n";return 2;}try{auto r=probeKimiWrapper(a[2],a.size()==4?a[3]:QString{});std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--study-kimi-budget"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=8&&a.size()!=9){std::cerr<<"Usage: --study-kimi-budget CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin RECEIVER.moex [VECTORS.json]\n";return 2;}try{auto r=studyKimiResidualBudget(a[2],a[3],a[4],a[5],a[6],a[7],a.size()==9?a[8]:QString{});std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-kimi-residual"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=7&&a.size()!=8){std::cerr<<"Usage: --probe-kimi-residual CAPSULE.moex INDEX CONFIG SHARD02_HEADER ADAPTERS.bin [VECTORS.json]\n";return 2;}try{auto r=probeKimiUnitResidual(a[2],a[3],a[4],a[5],a[6],a.size()==8?a[7]:QString{});std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--export-kimi-capsule"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=7){std::cerr<<"Usage: --export-kimi-capsule INDEX CONFIG SHARD02_HEADER SLICE.bin NEW.moex\n";return 2;}try{const QFileInfo dst(a[6]);require(a[6].endsWith(".moex",Qt::CaseInsensitive)&&!dst.exists()&&!dst.isSymLink(),"Choose a new .moex path; no overwrite");auto cat=readCatalog(a[2]);auto meta=readKimiMetadata(cat,a[3],a[4]);auto r=exportKimiCapsule(readKimiRegion(cat,meta,a[5]),a[6]);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--inspect-kimi-capsule"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3){std::cerr<<"Usage: --inspect-kimi-capsule CAPSULE.moex\n";return 2;}try{std::cout<<QJsonDocument(inspectKimiCapsule(a[2])).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--verify-kimi-capsule"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=7){std::cerr<<"Usage: --verify-kimi-capsule CAPSULE.moex INDEX CONFIG SHARD02_HEADER SLICE.bin\n";return 2;}try{auto cat=readCatalog(a[3]);auto meta=readKimiMetadata(cat,a[4],a[5]);auto r=verifyKimiCapsule(a[2],readKimiRegion(cat,meta,a[6]));std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-kimi-capsule"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=3&&a.size()!=4){std::cerr<<"Usage: --probe-kimi-capsule CAPSULE.moex [VECTORS.json]\n";return 2;}try{auto r=probeKimiCapsule(a[2],a.size()==4?a[3]:QString{});std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--kimi-latent-probe"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=6&&a.size()!=7){std::cerr<<"Usage: --kimi-latent-probe INDEX CONFIG SHARD02_HEADER SLICE.bin [VECTORS.json]\n";return 2;}try{auto cat=readCatalog(a[2]);auto meta=readKimiMetadata(cat,a[3],a[4]);auto region=readKimiRegion(cat,meta,a[5]);auto result=probeKimiLatent(region,a.size()==7?a[6]:QString{});std::cout<<QJsonDocument(result).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--kimi-storage-map"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=6){std::cerr<<"Usage: --kimi-storage-map INDEX CONFIG SHARD02_HEADER SLICE.bin\n";return 2;}try{auto cat=readCatalog(a[2]);auto meta=readKimiMetadata(cat,a[3],a[4]);auto region=readKimiRegion(cat,meta,a[5]);QJsonArray matrices;for(const auto&m:region.matrix)matrices<<kimiStorageMap(m);QJsonObject result{{"schema","weightlab.kimi-storage-maps/1"},{"regionSHA256",region.sourceDigest},{"wholeShardVerified",false},{"matrices",matrices},{"training",false},{"canStage",false}};std::cout<<QJsonDocument(result).toJson(QJsonDocument::Compact).constData()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--kimi-storage-block"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=9){std::cerr<<"Usage: --kimi-storage-block INDEX CONFIG SHARD02_HEADER SLICE.bin w1|w2|w3 ROW GROUP\n";return 2;}try{bool x=false,y=false;const int row=a[7].toInt(&x),g=a[8].toInt(&y);require(x&&y,"Use a zero-based row and group");const QStringList roles{"w1","w2","w3"};int k=roles.indexOf(a[6]);require(k>=0,"Select physical matrix w1, w2 or w3");auto cat=readCatalog(a[2]);const auto m=readKimiMetadata(cat,a[3],a[4]);auto data=readKimiRegion(cat,m,a[5]);std::cout<<QJsonDocument(kimiStorageBlock(data,k,row,g)).toJson(QJsonDocument::Compact).constData()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--kimi-expert-preflight"){
    QCoreApplication cli(argc,argv);auto a=cli.arguments();if(a.size()!=7&&a.size()!=8){std::cerr<<"Usage: --kimi-expert-preflight INDEX CONFIG SHARD_02_RAW_HEADER_JSON_OR_SAFETENSORS_PREFIX LAYER EXPERT [VERIFIED_REFERENCE.moex]\n";return 2;}
    try{bool la=false,ex=false;int layer=a[5].toInt(&la),expert=a[6].toInt(&ex);require(la&&ex,"Integer layer and expert expected");const auto c=readCatalog(a[2]);auto m=readKimiMetadata(c,a[3],a[4]);Model target;if(a.size()==8)target=readKimiReference(a[7]);auto result=kimiExpertPreflight(c,m,layer,expert,a.size()==8?&target:nullptr);std::cout<<QJsonDocument(result).toJson().toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--study-granite-router-bias"){
    QCoreApplication cli(argc,argv);auto a=cli.arguments();if((a.size()!=6&&a.size()!=7)||(a.size()==7&&a[6]!="--full-logits")){std::cerr<<"Usage: --study-granite-router-bias BASE_INDEX CANONICAL_DONOR TOKEN_IDS FIXED_OFFSET [--full-logits]\n";return 2;}
    try{auto r=studyGraniteRouterBias(a[2],a[3],parseReplayTokens(a[4]),checkedRouterBias(a[5]),a.size()==7);std::cout<<QJsonDocument(r).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--export-olmoe-expert"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=8){std::cerr<<"Usage: weightlab-studio --export-olmoe-expert INDEX CONFIG SHARD_03 LAYER EXPERT NEW.moex\n";return 2;}bool y=false,z=false;int l=a[5].toInt(&y),e=a[6].toInt(&z);if(!y||!z)return 2;try{std::cout<<QJsonDocument(exportOlmoeShard(a[2],a[3],a[4],l,e,a[7])).toJson().toStdString();return 0;}catch(const std::exception&bad){std::cerr<<bad.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--assess-exact-width"){
    QCoreApplication cli(argc,argv);auto a=cli.arguments();if(a.size()!=4){std::cerr<<"Usage: --assess-exact-width VERIFIED_ARCHIVE.moex SMALLER_WIDTH\n";return 2;}try{bool ok=false;int width=a[3].toInt(&ok);require(ok,"Integer width expected");std::cout<<QJsonDocument(inspectExactWidth(a[2],width)).toJson().toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--catalog-only"){
    QCoreApplication cli(argc,argv);auto a=cli.arguments();if(a.size()<3||a.size()>4){std::cerr<<"Usage: weightlab-studio --catalog-only INDEX [EXACT_TENSOR_NAME]\n";return 2;}
    try{auto c=readCatalog(a[2]);std::cout<<QJsonDocument(catalogSummary(c,a.size()==4?a[3]:QString{})).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--bridge-expert"){
    QCoreApplication app(argc,argv);auto a=app.arguments();if(a.size()!=4){std::cerr<<"Usage: weightlab-studio --bridge-expert INPUT NEW_OUTPUT\n";return 2;}try{std::cout<<QJsonDocument(bridgeExpert(a[2],a[3])).toJson().toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--score-matched-router-cohort"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=5){std::cerr<<"Usage: weightlab-studio --score-matched-router-cohort BASE.index.json OLMOE-L12E0.moex PINNED-13-ARTICLE-MANIFEST.json\n";return 2;}try{std::cout<<QJsonDocument(runRouterPolicyCohort(a[2],a[3],a[4])).toJson(QJsonDocument::Compact).constData()<<'\n';return 0;}catch(const Error&e){std::cerr<<e.what()<<'\n';return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--score-foreign-cohort"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=5){std::cerr<<"Usage: weightlab-studio --score-foreign-cohort BASE.index.json OLMOE-L12-E0.moex PINNED-COHORT.json\n";return 2;}try{std::cout<<QJsonDocument(runForeignCohort(a[2],a[3],a[4])).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--trial-foreign-coordinates"){QCoreApplication c(argc,argv);auto a=c.arguments();if((a.size()!=5&&a.size()!=6)||(a.size()==6&&a[5]!="--full-logits")){std::cerr<<"Usage: weightlab-studio --trial-foreign-coordinates BASE.index.json OLMOE-L12-E0.moex ID,ID[,ID…] [--full-logits]\n";return 2;}try{std::cout<<QJsonDocument(studyForeignTokens(a[2],a[3],parseReplayTokens(a[4]),a.size()==6)).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--study-granite-token-conditions"){QCoreApplication c(argc,argv);auto a=c.arguments();if((a.size()!=5&&a.size()!=6)||(a.size()==6&&a[5]!="--full-logits")){std::cerr<<"Usage: weightlab-studio --study-granite-token-conditions BASE.index.json PINNED-L0E0.moex ID,ID[,ID…] [--full-logits]\n";return 2;}try{std::cout<<QJsonDocument(contrastGraniteTokens(a[2],a[3],parseReplayTokens(a[4]),a.size()==6)).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--score-granite-tokens"){QCoreApplication c(argc,argv);auto a=c.arguments();if((a.size()!=4&&a.size()!=5)||(a.size()==5&&a[4]!="--full-logits")){std::cerr<<"Usage: weightlab-studio --score-granite-tokens BASE.index.json ID,ID[,ID…] [--full-logits]\n";return 2;}try{std::cout<<QJsonDocument(scoreGraniteTokens(a[2],parseReplayTokens(a[3]),a.size()==5)).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--replay-granite-block"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=5){std::cerr<<"Usage: weightlab-studio --replay-granite-block BASE.index.json PINNED-DONOR.moex ID[,ID…]\n";return 2;}try{std::cout<<QJsonDocument(replayGraniteBlock(a[2],a[3],parseReplayTokens(a[4]))).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--expert-orbit"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=4){std::cerr<<"Usage: weightlab-studio --expert-orbit CHECKPOINT.safetensors BINDING.json\n";return 2;}try{auto report=expertOrbit(a[2],readBinding(a[3]));std::cout<<QJsonDocument(report).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--export-projected-expert"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=6){std::cerr<<"Usage: weightlab-studio --export-projected-expert SOURCE.moex RECEIVER.moex even|odd NEW.moex\n";return 2;}try{std::cout<<QJsonDocument(exportProjectedExpert(a[2],a[3],a[4]=="even"?0:a[4]=="odd"?1:-1,a[5])).toJson(QJsonDocument::Compact).constData()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--verify-projected-expert"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=5){std::cerr<<"Usage: weightlab-studio --verify-projected-expert DERIVED.moex SOURCE.moex RECEIVER.moex\n";return 2;}try{std::cout<<QJsonDocument(verifyProjectedExpert(a[2],a[3],a[4])).toJson(QJsonDocument::Compact).constData()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-projected-expert"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()<3||a.size()>4){std::cerr<<"Usage: weightlab-studio --probe-projected-expert DERIVED.moex [VECTORS.json]\n";return 2;}try{std::cout<<QJsonDocument(probeProjectedExpert(a[2],a.value(3))).toJson(QJsonDocument::Compact).constData()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--olmoe-shard-atlas"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=5){std::cerr<<"Usage: weightlab-studio --olmoe-shard-atlas INDEX.json CONFIG.json SHARD03.safetensors\n";return 2;}try{std::cout<<QJsonDocument(olmoeCoverage(a[2],a[3],a[4])).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--coordinate-projection"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()<4||a.size()>5){std::cerr<<"Usage: weightlab-studio --coordinate-projection SOURCE.moex RECEIVER.moex [VECTORS.json]\n";return 2;}try{std::cout<<QJsonDocument(compareCoordinateProjection(a[2],a[3],a.value(4))).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--study-width"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()<4||a.size()>5){std::cerr<<"Usage: weightlab-studio --study-width FILE.moex KEEP [LOCAL-VECTORS.json]\n";return 2;}try{bool ok=false;const int k=a[3].toInt(&ok);require(ok&&k>0,"Expected a positive retained width");std::cout<<QJsonDocument(studyWidth(a[2],k,a.value(4))).toJson(QJsonDocument::Compact).toStdString()<<"\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--inspect-quant-block"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()!=6){std::cerr<<"Usage: weightlab-studio --inspect-quant-block FILE.moex gate|up|down ROW BLOCK\n";return 2;}try{bool rowOK=false,blockOK=false;const int row=a[4].toInt(&rowOK),block=a[5].toInt(&blockOK);require(rowOK&&blockOK&&row>=0&&block>=0,"Expected nonnegative row and block indices");auto z=quantBlock(openQuantLens(a[2]),a[3],row,block);std::cout<<QJsonDocument(z).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--routed-study"){QCoreApplication c(argc,argv);auto a=c.arguments();if(a.size()<4||a.size()>5){std::cerr<<"Usage: weightlab-studio --routed-study BASE.index.json INSTRUCT-L0E0.moex [VECTORS.json]\n";return 2;}try{auto o=compareRoutedStudy(a[2],a[3],a.size()==5?a[4]:QString{});std::cout<<QJsonDocument(o).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--probe-expert"){
    QCoreApplication cli(argc,argv);auto a=cli.arguments();if(a.size()<3||a.size()>4){std::cerr<<"Usage: weightlab-studio --probe-expert EXPERT.moex [LOCAL_VECTORS.json]\n";return 2;}
    try{auto r=probeExpert(a[2],a.size()==4?a[3]:QString{});std::cout<<QJsonDocument(r).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--materialize-set"){
    QCoreApplication cli(argc,argv);auto a=cli.arguments();if(a.size()!=4){std::cerr<<"Usage: weightlab-studio --materialize-set INDEX.safetensors.index.json NEW.safetensors\n";return 2;}
    try{auto result=materializeSet(loadModel(a[2]),a[3]);std::cout<<QJsonDocument(result).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--inspect"){
    QCoreApplication cli(argc,argv);const auto a=cli.arguments();if(a.size()<3||a.size()>4){std::cerr<<"Usage: weightlab-studio --inspect MODEL [EXACT_TENSOR_NAME]\n";return 2;}
    try{auto m=loadModel(a[2]);QJsonObject roles;for(auto i=m.roleCounts.cbegin();i!=m.roleCounts.cend();++i)roles[i.key()]=i.value();QJsonArray parts;
        for(const auto&part:m.shards)parts.append(QJsonObject{{"name",part.name},{"bytes",QString::number(part.bytes)},{"headerSHA256",part.headerHash}});
        QJsonObject o{{"schema","weightlab.atlas-summary/1"},{"format",m.format},{"tensorCount",m.tensors.size()},
          {"representedLayers",m.layers.size()-(m.layers.contains(-1)?1:0)},{"elements",QString::number(m.elements)},
          {"tensorBytes",QString::number(m.storageBytes)},{"roles",roles},{"shards",parts},{"inference",false},
          {"evidence","Stored descriptors; role labels use explicit name patterns, not measured activations."}};
        if(a.size()==4){int found=-1;for(int i=0;i<m.tensors.size();i++)if(m.tensors[i].name==a[3]){found=i;break;}require(found>=0,"No exact tensor match");
            const auto&t=m.tensors[found];auto sampled=sample(m,found,16);QJsonArray dims,values;for(auto n:t.shape)dims.append(QString::number(n));for(double v:sampled.values)values.append(std::isfinite(v)?QJsonValue(v):QJsonValue());
            o["selection"]=QJsonObject{{"name",t.name},{"role",t.role},{"scope",t.scope},{"blockOrdinal",t.layer<0?QJsonValue(QJsonValue::Null):QJsonValue(t.layer)},{"groupLabel",m.groupLabel(t.group)},{"dtype",t.dtype},{"dimensions",dims},
               {"file",t.shard>=0?m.shards[t.shard].name:m.filename},{"offset",QString::number(t.offset)},{"bytes",QString::number(t.bytes)},{"prefix",values},{"rawBytes",sampled.rawBytes},{"nonFinite",sampled.nonFinite}};
        }
        std::cout<<QJsonDocument(o).toJson(QJsonDocument::Indented).toStdString();return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--inspect-routing"){QCoreApplication cli(argc,argv);auto args=cli.arguments();if(args.size()!=3){std::cerr<<"Usage: weightlab-studio --inspect-routing REPORT.json\n";return 2;}try{auto r=readEvidence(args[2]);require(!r.routes.isEmpty(),r.routeError.isEmpty()?"No recorded routing diagnostics":r.routeError);std::cout<<QJsonDocument(r.routes).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
  if(argc>=2&&QByteArray(argv[1])=="--inspect-report"){
    QCoreApplication cli(argc,argv);auto args=cli.arguments();if(args.size()!=3){std::cerr<<"Usage: weightlab-studio --inspect-report REPORT.json\n";return 2;}
    try{auto r=readEvidence(args[2]);QJsonArray slices;for(const auto&s:r.slices){QJsonArray contrasts;if(r.identity)for(const auto&c:s.contrasts)contrasts.append(QJsonObject{{"treatment",c.treatment},{"reference",c.reference},{"gain",c.gain},{"confidenceInterval",c.hasInterval?QJsonValue(QJsonArray{c.low,c.high}):QJsonValue(QJsonValue::Null)}});
        slices.append(QJsonObject{{"name",s.name},{"groups",s.groups},{"scoredTokens",QString::number(s.tokens)},{"contrasts",contrasts}});}
        QJsonObject result{{"schema","weightlab.native-evidence/1"},{"source","imported, not rerun"},{"identityPassed",r.identity},{"dataset",r.dataset},{"confidence",r.confidence},{"slices",slices}};std::cout<<QJsonDocument(result).toJson(QJsonDocument::Indented).toStdString();return 0;}
    catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--export-expert"){
    QCoreApplication cli(argc,argv);auto args=cli.arguments();if(args.size()!=6){std::cerr<<"Usage: weightlab-studio --export-expert MODEL BINDING SLOT NEW.moex\n";return 2;}
    bool ok=false;int slot=args[4].toInt(&ok);if(!ok)return 2;
    try{auto r=exportExpertMoex(loadModel(args[2]),readBinding(args[3]),slot,args[5]);QJsonObject o{{"output",QFileInfo(r.path).fileName()},{"bytes",QString::number(r.bytes)},{"sha256",r.fileHash},{"manifestSHA256",r.manifestHash},{"chunks",r.chunks}};std::cout<<QJsonDocument(o).toJson(QJsonDocument::Indented).toStdString();return 0;}
    catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--granite-binding"){
    QCoreApplication cli(argc,argv);auto args=cli.arguments();if(args.size()!=4){std::cerr<<"Usage: weightlab-studio --granite-binding LOCAL_CHECKPOINT LAYER\n";return 2;}
    bool ok=false;int layer=args[3].toInt(&ok);if(!ok)return 2;try{auto b=knownGraniteBinding(args[2],layer);std::cout<<QJsonDocument(b.source).toJson(QJsonDocument::Indented).toStdString();return 0;}
    catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&(QByteArray(argv[1])=="--plan-calibrated-router"||QByteArray(argv[1])=="--apply-calibrated-router")){
    QCoreApplication cli(argc,argv);auto v=cli.arguments();bool apply=v[1]=="--apply-calibrated-router";
    if(v.size()!=(apply?9:7)){std::cerr<<"Usage: weightlab-studio --plan-calibrated-router MODEL BINDING SLOT ROW.bin RECEIPT.json, or --apply-calibrated-router MODEL BINDING SLOT ROW.bin RECEIPT.json REVIEW_SHA NEW.safetensors\n";return 2;}
    bool ok=false;int slot=v[4].toInt(&ok);if(!ok){std::cerr<<"Invalid target slot\n";return 2;}
    try{
      QFile rf(v[5]);require(rf.open(QIODevice::ReadOnly),"Cannot read calibrated router row: "+v[5]);const auto rowBytes=rf.readAll();
      QFile cf(v[6]);require(cf.open(QIODevice::ReadOnly),"Cannot read calibration receipt: "+v[6]);QJsonParseError pe{};const auto doc=QJsonDocument::fromJson(cf.readAll(),&pe);
      require(pe.error==QJsonParseError::NoError&&doc.isObject(),"Invalid calibration receipt JSON");
      auto o=stageCalibratedRouterRow(v[2],readBinding(v[3]),slot,rowBytes,doc.object(),apply?v[8]:QString{},apply?v[7]:QString{});
      std::cout<<QJsonDocument(o.json()).toJson(QJsonDocument::Indented).toStdString();return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&(QByteArray(argv[1])=="--plan-router-redirect"||QByteArray(argv[1])=="--apply-router-redirect")){
    QCoreApplication cli(argc,argv);auto v=cli.arguments();bool apply=v[1]=="--apply-router-redirect";
    if(v.size()!=(apply?8:6)){std::cerr<<"Usage: --plan-router-redirect MODEL BINDING A B, or --apply-router-redirect MODEL BINDING A B REVIEW_SHA NEW.safetensors\n";return 2;}
    bool yes=false,also=false;auto a=v[4].toInt(&yes),b=v[5].toInt(&also);if(!yes||!also)return 2;
    try{auto o=reindexSlots(v[2],readBinding(v[3]),a,b,apply?v[7]:QString{},apply?v[6]:QString{}, {},true);std::cout<<QJsonDocument(o.json()).toJson(QJsonDocument::Indented).toStdString();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  if(argc>=2&&QByteArray(argv[1])=="--plan-reindex"){
    QCoreApplication cli(argc,argv);const auto args=cli.arguments();if(args.size()!=6){std::cerr<<"Usage: weightlab-studio --plan-reindex TARGET BINDING SLOT_A SLOT_B\n";return 2;}
    bool okA=false,okB=false;int a=args[4].toInt(&okA),b=args[5].toInt(&okB);if(!okA||!okB)return 2;
    try{const auto p=reindexSlots(args[2],readBinding(args[3]),a,b);std::cout<<QJsonDocument(p.json()).toJson(QJsonDocument::Indented).toStdString();return 0;}
    catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  // Read-only pipeline entry point: no window system or writable output is required.
  if(argc>=2&&QByteArray(argv[1])=="--plan-transfer"){
    QCoreApplication cli(argc,argv);const auto args=cli.arguments();
    if(args.size()!=6){std::cerr<<"Usage: weightlab-studio --plan-transfer ARCHIVE.moex TARGET.safetensors TARGET.binding.json SLOT\n";return 2;}
    bool ok=false;int slot=args[5].toInt(&ok);if(!ok){std::cerr<<"Invalid target slot\n";return 2;}
    try{auto p=transferExpert(args[2],args[3],readBinding(args[4]),slot);
        std::cout<<QJsonDocument(p.json()).toJson(QJsonDocument::Indented).toStdString();return p.allowed?0:3;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
  }
  QApplication app(argc,argv);QCoreApplication::setApplicationName("WeightLab Studio");QCoreApplication::setApplicationVersion("0.4.0");installTheme(app);
  QCommandLineParser parser;parser.setApplicationDescription("Native checkpoint atlas, controlled no-training studies, and verified new-file workflows. Use --help for the full offline directory.");parser.addHelpOption();parser.addVersionOption();
  parser.addOption({{"o","open"},"Open a local checkpoint.","path"});parser.addOption({"self-test","Run private integration checks using original synthetic controls.","fixture-directory"});parser.addOption({"proof-dir","Directory for self-test PNGs.","directory"});parser.addOption({"report","Open an existing measured evaluation report in native Evidence Desk.","path"});parser.addOption({"ui-smoke","Show the actual window and save one native capture to a NEW PNG before quitting.","new-png"});parser.process(app);
  try{if(parser.isSet("self-test")){require(parser.isSet("proof-dir"),"--self-test requires --proof-dir");return selfTest(app,parser.value("self-test"),parser.value("proof-dir"));}
    if(parser.isSet("report")){showEvidenceDialog(readEvidence(parser.value("report")));return 0;}
    MainWindow main;main.show();
    if(parser.isSet("ui-smoke")){
        const auto output=parser.value("ui-smoke");require(output.endsWith(".png",Qt::CaseInsensitive)&&!QFileInfo::exists(output),"Choose a new PNG for the native smoke capture");
        auto capture=[&app,&main,output](bool opened){if(!opened){app.exit(1);return;}QTimer::singleShot(150,&main,[&app,&main,output]{
            main.repaint();auto p=main.grab();QFile f(output);
            if(!main.isVisible()||p.isNull()||!f.open(QIODevice::WriteOnly|QIODevice::NewOnly)){app.exit(1);return;}
            bool ok=p.save(&f,"PNG")&&f.flush();f.close();
            if(ok)std::cout<<"Native Qt platform: "<<QApplication::platformName().toStdString()<<" · "<<p.width()<<" × "<<p.height()<<"\n";
            app.exit(ok?0:1);});};
        QTimer::singleShot(0,&main,[&main,&parser,capture]{if(parser.isSet("open"))main.openModelAsync(parser.value("open"),capture);else capture(true);});
        return app.exec();
    }
    if(parser.isSet("open"))QTimer::singleShot(0,&main,[&main,&parser]{main.openModelAsync(parser.value("open"));});
    return app.exec();
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

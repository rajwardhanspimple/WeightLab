namespace{
class ActionFilter final:public QLineEdit{
public:std::function<void(int)> step;std::function<void()> activate;
protected:void keyPressEvent(QKeyEvent*e)override{if(e->modifiers()==Qt::NoModifier&&(e->key()==Qt::Key_Up||e->key()==Qt::Key_Down)){if(step)step(e->key()==Qt::Key_Up?-1:1);e->accept();return;}
    if((e->key()==Qt::Key_Return||e->key()==Qt::Key_Enter)&&(e->modifiers()==Qt::NoModifier||e->modifiers()==Qt::KeypadModifier)){if(activate)activate();e->accept();return;}QLineEdit::keyPressEvent(e);}
};
}
void MainWindow::chooseAction(){
    if(jobThread_){fail("Finish or cancel the current local operation first.",false);return;}
    struct Item{QString group,title,note,need;std::function<void()>run;};QVector<Item> all;
    const bool opened=model_&&!model_->stale,single=opened&&model_->editableCheckpoint(),bound=single&&bool(binding_),writable=bound&&binding_->source["profile"]!=ArchiveOnlyProfile;
    auto add=[&](QString g,QString title,QString note,bool ready,QString need,std::function<void()> fn){all.append({g,title,note,ready?QString{}:need,fn});};
    add("Help","Browse offline workflow guide","Find what each command reads, computes or writes. Copying a template never runs it.",true,{},[this]{showWorkflowGuide(this);});
    add("Files","Open checkpoint or archive","Browse a local file or sharded SafeTensors index.",true,{},[this]{chooseFile();});
    add("Evidence","Open evaluation report","Read imported outcomes, identity checks and paired intervals. No rerun.",true,{},[this]{auto p=QFileDialog::getOpenFileName(this,"Open recorded evaluation report",{},"WeightLab evaluation report (*.json)");if(p.isEmpty())return;try{showEvidenceDialog(readEvidence(p),this);}catch(const std::exception&e){fail(QString::fromUtf8(e.what()),true);}});
    add("Catalog","Open index catalog without weights","Explore named tensor membership by shard and layer; local weight files not required.",true,{},[this]{chooseCatalog();});
    add("Files","Combine local shards","Write a verified new single-file checkpoint, preserving each tensor.",opened&&!model_->shards.isEmpty(),"Open a local .safetensors.index.json set first.",[this]{chooseMaterialization();});
    add("Atlas","Search tensor hierarchy","Focus the explorer search field.",opened,"Open a checkpoint first.",[this]{showNarrowSide(false);search_->setFocus();search_->selectAll();});
    add("Atlas","Stacked layer overview","Compare overall storage depth across layers.",opened,"Open a checkpoint first.",[this]{setMode(ViewMode::Stack);});
    add("Atlas","Exploded role banks","Separate role lanes; missing roles leave holes.",opened,"Open a checkpoint first.",[this]{setMode(ViewMode::Exploded);});
    add("Atlas","Compare linked layouts","Inspect the same stored role groups in Stack and Exploded with one camera.",opened&&!model_->layers.isEmpty(),"Open a local checkpoint with indexed tensor groups.",[this]{showLinkedAtlas(*model_,selectedLayer_,viewport_->camera(),viewport_->separation(),this);});
    add("Atlas","Isolate selected layer","Inspect individual tensors and page dense layers.",opened,"Open a checkpoint first.",[this]{setMode(ViewMode::Layer);});
    add("Atlas","Focus selected tensor","Inspect exact stored shape, role family and source interval.",opened&&selectedTensor_>=0,"Select a tensor in the hierarchy or Layer view.",[this]{chooseTensorFocus();});
    add("Atlas","Reset camera","Restore the spatial view without changing the loaded file.",opened,"Open a checkpoint first.",[this]{viewport_->resetCamera();});
    add("Binding","Load trusted binding","Match the single-file checkpoint digest before enabling edits.",single,"Open a full single-file SafeTensors checkpoint, not a standalone expert.",[this]{chooseBinding();});
    add("Trial","Score fixed foreign coordinates","Test a pinned OLMoE expert inside Granite on explicit token IDs. No model writes.",opened&&knownRoutedBase(*model_),"Open the exact local two-shard Granite Base index.",[this]{chooseForeignTrial();});
    add("Expert","Compare cross-width coordinate projections","Try two declared index maps without writing a checkpoint.",opened&&model_->canProbe(),"Open the wider floating-point MOEX source first.",[this]{chooseCoordinateProjection();});
    add("Expert","Export pinned OLMoE shard expert","Archive one complete expert; verify the whole third shard, not the full model.",opened&&model_->readOnlySourceShard,"Open the pinned OLMoE third shard with its configuration and index beside it.",[this]{chooseOlmoeExport();});
    add("Binding","Verify known Granite profile","Verify the pinned publisher checkpoint and choose a layer.",single&&knownGraniteCandidate(*model_),"Requires the supported Granite Instruct checkpoint.",[this]{chooseGranitePreset();});
    add("Expert","Export expert .moex","Write one bound expert and verify the new archive.",bound,"Open a single-file checkpoint and load its matching binding.",[this]{chooseExport();});
    add("Expert","Compare incoming expert","Review an incoming archive against this bound target.",writable,"Open a single-file checkpoint and load its matching binding.",[this]{chooseTransfer();});
    add("Expert","Exchange MOEX and standalone SafeTensors","Write a verified new tensor file or restore the original expert archive. No model or numeric changes.",opened&&(model_->verifiedArchive||model_->expertInterchange),"Open a verified .moex or a labeled expert interchange first.",[this]{chooseInterchange();});
    add("Expert","Probe expert response","Run an isolated SwiGLU operator on explicit diagnostic vectors.",opened&&model_->canProbe(),"Open a verified F32, F16 or BF16 .moex expert archive.",[this]{chooseProbe();});
    add("Atlas","Explore bound expert orbit","See physical per-slot gate, up and down slices, not routing traffic.",opened&&model_->editableCheckpoint()&&bool(binding_),"Open one checkpoint and load its exact binding.",[this]{chooseExpertOrbit();});
    add("Expert","Check exact channel contraction","Find only provable inert or duplicate-channel reductions, without a checkpoint target.",opened&&model_->canProbe()&&model_->archiveManifest["source"].toObject()["intermediate"].toInt()>1,"Open a verified unquantized .moex v2 expert with at least two channels.",[this]{chooseExactFold();});
    add("Router","Study fixed router offset","A read-only, no-training intervention on the verified Granite donor’s L0/E0 selection score.",opened&&knownRoutedBase(*model_),"Open the materialized pinned Granite Base index and config.",[this]{chooseRouterBias();});
    add("Evidence","Compare complete token conditions","Four rerun forward passes on known next-token targets; a read-only, pinned experiment.",opened&&knownRoutedBase(*model_),"Open the pinned original Granite Base index, both original shards and config.json.",[this]{chooseTokenContrast();});
    add("Evidence","Score original Granite token sequence","Teacher-forced baseline through all 24 layers and the tied vocabulary; no weight changes.",opened&&knownRoutedBase(*model_),"Open the complete pinned Granite Base index with original config.json and both shards.",[this]{chooseTokenScore();});
    add("Evidence","Replay first causal Granite block","Trace actual token embeddings through attention, routing and the first decoder output.",opened&&knownRoutedBase(*model_),"Open the complete pinned Granite Base index with original config.json and both shards.",[this]{chooseCausalReplay();});
    add("Expert","Study narrower expert width","Compare same-basis mathematical width reduction without training or file changes.",opened&&model_->canProbe(),"Open a verified floating-point MOEX expert.",[this]{chooseWidthStudy();});
    add("Expert","Inspect quantized weights","Decode one stored NVFP4 block using its verified packed bytes and scales.",opened&&canQuantLens(*model_),"Open a verified narrow NVFP4 MOEX (up to 192 MiB).",[this]{chooseQuantLens();});
    add("Study","Compare routed Granite responses","Evaluate the pinned Base layer-0 mixture on explicit inputs, using the two original checkpoints. No write.",opened&&knownRoutedBase(*model_),"Open the pinned local two-shard Granite Base index.",[this]{chooseRoutedStudy();});
    add("Router","Exchange router and experts","Move both expert identities and router rows together.",writable&&binding_->count>1,"Requires a matching binding with multiple routed slots.",[this]{chooseReindex();});
    add("Router","Redirect router traffic only","Deliberately change two gate rows; all expert weights stay fixed.",writable&&binding_->count>1,"Requires a matching binding with multiple routed slots.",[this]{chooseReindex(true);});
    QDialog d(this);d.setWindowTitle("WeightLab · Studio actions");d.setAccessibleName("Search Studio actions");auto*layout=new QVBoxLayout(&d);layout->addWidget(label("STUDIO ACTIONS   /   CTRL + K","eyebrow"));layout->addWidget(label("What do you want to do?","hero"));
    auto*q=new ActionFilter;q->setPlaceholderText("Filter actions: shards, evidence, router, layer…");q->setAccessibleName("Filter Studio actions");layout->addWidget(q);
    auto*list=new QListWidget;list->setAccessibleName("Available and unavailable Studio actions");layout->addWidget(list,1);auto*info=label("","small");info->setWordWrap(true);info->setAccessibleName("Selected action requirement");layout->addWidget(info);
    auto*buttons=new QDialogButtonBox(QDialogButtonBox::Cancel);auto*run=buttons->addButton("Open action",QDialogButtonBox::AcceptRole);run->setDefault(true);layout->addWidget(buttons);
    auto update=[&]{auto*i=list->currentItem();if(!i){info->setText("No matching action.");run->setEnabled(false);return;}const auto&v=all[i->data(Qt::UserRole).toInt()];info->setText(v.need.isEmpty()?v.note:"Unavailable · "+v.need);run->setEnabled(v.need.isEmpty());};
    auto draw=[&]{list->clear();auto words=q->text().simplified().split(' ',Qt::SkipEmptyParts);int first=-1;for(int i=0;i<all.size();++i){auto&v=all[i];QString hay=v.title+" "+v.group+" "+v.note;bool match=true;for(const auto&w:words)if(!hay.contains(w,Qt::CaseInsensitive)){match=false;break;}if(!match)continue;
       auto*item=new QListWidgetItem(v.group+"   /   "+v.title+(v.need.isEmpty()?"":"   ·   unavailable"),list);item->setData(Qt::UserRole,i);item->setToolTip(v.need.isEmpty()?v.note:v.need);if(!v.need.isEmpty())item->setForeground(Muted);if(first<0&&v.need.isEmpty())first=list->count()-1;}
       list->setCurrentRow(first>=0?first:(list->count()?0:-1));update();};
    auto accept=[&]{if(run->isEnabled()&&list->currentItem())d.accept();};q->step=[&](int delta){if(list->count()>0)list->setCurrentRow(qBound(0,list->currentRow()+delta,list->count()-1));};q->activate=accept;QObject::connect(q,&QLineEdit::textChanged,&d,[&]{draw();});QObject::connect(list,&QListWidget::currentRowChanged,&d,[&]{update();});QObject::connect(list,&QListWidget::itemActivated,&d,[&]{accept();});
    QObject::connect(buttons,&QDialogButtonBox::accepted,&d,accept);QObject::connect(buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);
    draw();q->setFocus();auto*s=QGuiApplication::primaryScreen();auto size=s?s->availableGeometry().size():QSize(800,600);d.resize(qMin(610,size.width()-40),qMin(460,size.height()-60));
    if(d.exec()==QDialog::Accepted&&list->currentItem()){auto i=list->currentItem()->data(Qt::UserRole).toInt();if(all[i].need.isEmpty())all[i].run();}
}

// Immutable publisher revision; no network, fuzzy model match or basename trust.
bool knownGraniteCandidate(const Model&m){return m.format=="SafeTensors"&&m.fileBytes==2669283096ULL&&m.tensors.size()==218&&m.layers.contains(23);}
Binding knownGraniteBinding(const QString&path,int layer,const Progress&progress){
    require(layer>=0&&layer<24,"The pinned Granite Instruct checkpoint has layers 0–23");
    QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));const auto m=readModelOpen(f,path,progress);
    require(knownGraniteCandidate(m),"Not the supported single-file Granite Instruct candidate");
    static const QString digest="ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1";
    require(hashSegment(f,0,m.fileBytes,nullptr,nullptr,progress,"Matching full IBM publisher checkpoint SHA-256")==digest,"Publisher SHA-256 mismatch; no built-in binding was applied");
    QJsonArray ids;for(int i=0;i<32;++i)ids.append(i);
    // An identity namespace anchored solely to this full file, deliberately
    // NOT a claim that a different Granite checkpoint shares its coordinates.
    const auto basis=QString::fromLatin1(QCryptographicHash::hash("weightlab.native.pinned-file-basis/1:"+digest.toLatin1(),QCryptographicHash::Sha256).toHex());
    auto b=parseBinding({{"schema","weightlab.binding/2"},{"profile","swiglu-v1"},{"checkpoint","ibm-granite/granite-3.1-1b-a400m-instruct"},
        {"revision","0da7a48b0276d500ce5922fd2b33944091fc6c09"},{"sha256",digest},{"basisSha256",basis},{"layer",layer},{"expertIds",ids},
        {"topK",8},{"hidden",1024},{"intermediate",512},{"precision","BF16"},{"layout","stacked"},{"router","softmax-topk-renorm"}});
    (void)boundSlot(m,b,0);return b;
}

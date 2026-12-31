// Build against each compared native source revision. Timings include parsing,
// classification, sort, membership digest and raw-index recheck, not this oracle.
#include "catalog/catalog.hpp"
#include <algorithm>
#include <iostream>
int main(int argc,char**argv){
    if(argc!=2)return 2;QElapsedTimer timer;timer.start();auto c=wl::readCatalog(QString::fromLocal8Bit(argv[1]));auto ms=timer.elapsed();
    auto names=c.byName.keys();std::sort(names.begin(),names.end());QCryptographicHash all(QCryptographicHash::Sha256);int fastGrammar=0;
    QRegularExpression syntax(R"(^language_model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w([123])\.weight_(scale|packed)$)");
    for(const auto&name:names){const auto&e=c.entries[c.byName[name]];const auto&g=c.groups[e.group];all.addData((name+QChar(0)+c.shards[e.shard]+QChar(0)+g.scope+QChar(0)+QString::number(g.ordinal)+QChar(0)+e.role+QChar(0)+QString::number(e.expert)+"\n").toUtf8());
        auto m=syntax.match(name);if(m.hasMatch()){bool layerOK=false,expertOK=false;int layer=m.captured(1).toInt(&layerOK),slot=m.captured(2).toInt(&expertOK);if(!layerOK||!expertOK)continue;++fastGrammar;if(g.scope!="Language layer"||g.ordinal!=layer||e.expert!=slot||e.role!=(m.captured(4)=="scale"?"Scale":"Expert"))return 3;}}
    QJsonObject o{{"openMilliseconds",ms},{"namedTensors",names.size()},{"explicitGrammarMatched",fastGrammar},{"semanticSHA256",QString::fromLatin1(all.result().toHex())},{"membershipSHA256",c.mapHash},{"indexSHA256",c.indexHash}};
    std::cout<<QJsonDocument(o).toJson(QJsonDocument::Compact).toStdString()<<'\n';
}

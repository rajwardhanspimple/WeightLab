// Optional private QA only. Reads the actual source index and header, no tensor payload.
// Enumerates all 896 physical L1 expert groups and 91 index-only later layers directly.
#include "engines/kimi/source/kimi-preflight.hpp"
#include <QtEndian>
#include <iostream>
using namespace wl;
int main(int argc,char**argv){QCoreApplication app(argc,argv);auto a=app.arguments();if(a.size()!=5)return 2;
try{const auto c=readCatalog(a[1]);const auto m=readKimiMetadata(c,a[2],a[3]);const auto ref=readKimiReference(a[4]);QFile hf(a[3]);require(hf.open(QIODevice::ReadOnly),"raw reference header absent");auto raw=hf.readAll();auto original=QJsonDocument::fromJson(raw).object();require(original.size()>5000,"expected full raw JSON header");U64 checks=0,counts=0,indexOnly=0;QSet<QString>names;
    for(int slot=0;slot<896;slot++){auto report=kimiExpertPreflight(c,m,1,slot,&ref);require(!report["wholeDonorShardVerified"].toBool()&&!report["donorTensorPayloadRead"].toBool()&&report["knownExpertStorageBytes"]=="17547264"&&report["descriptorCount"]==11,"untrue extraction or geometry");
        auto comp=report["comparison"].toObject();require(comp["referenceLoaded"].toBool()&&!comp["canStage"].toBool()&&comp["referenceManifestSHA256"]==ref.manifestHash&&comp["referenceHidden"]==1024,"untrue reference comparison");
        for(auto x:report["roles"].toArray()){auto v=x.toObject();QString n=v["tensor"].toString();auto stored=original[n].toObject();auto offsets=stored["data_offsets"].toArray();require(!stored.isEmpty()&&v["storedShape"]==stored["shape"]&&v["dtype"]==stored["dtype"]&&v["absoluteStart"].toString().toULongLong()==8+U64(raw.size())+U64(offsets[0].toDouble())&&v["absoluteEndExclusive"].toString().toULongLong()==8+U64(raw.size())+U64(offsets[1].toDouble()),"wrong pinned descriptor");if(v["expertLocal"].toBool()){require(!names.contains(n),"expert role duplicated");names<<n;}++checks;}
    }
    for(int layer=2;layer<93;layer++)for(int slot:{0,23,472,895}){auto report=kimiExpertPreflight(c,m,layer,slot);auto records=report["roles"].toArray();require(records.size()==11&&!report["comparison"].toObject()["referenceLoaded"].toBool(),"index-only profile record count");for(auto x:records){auto r=x.toObject();require(c.byName.contains(r["tensor"].toString()),"missing late index name");if(r["indexedShard"]!="model-00002-of-000096.safetensors"){require(r["dtype"].isNull()&&r["storedShape"].isNull()&&r["absoluteStart"].isNull()&&r["absoluteEndExclusive"].isNull(),"invented late descriptors");++indexOnly;}++counts;}}
    require(names.size()==5376,"incomplete 896×6 coverage");std::cout<<QJsonDocument(QJsonObject{{"sourceHeaderChecks",double(checks)},{"uniqueExpertRoles",names.size()},{"laterMembershipChecks",double(counts)},{"laterUnknownDescriptorChecks",double(indexOnly)},{"allDtypesShapesAndOffsetsMatched",true},{"wholePublisherWeightsRead",false}}).toJson().toStdString();return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}

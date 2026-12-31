#pragma once
#include "../core.hpp"
namespace wl {
struct QuantPlane {int rows=0,columns=0;QByteArray packed,block;U64 packedOffset=0,scaleOffset=0;double global=0,input=0,displayBound=0;};
struct QuantSnapshot {QString manifest,sourceFile;int layer=-1,slot=-1;QMap<QString,QuantPlane> planes;};
bool canQuantLens(const Model&);
QuantSnapshot openQuantLens(const QString&,const QString&expectedManifest={},const Progress&progress={});
QJsonObject quantBlock(const QuantSnapshot&,const QString&projection,int row,int block);
}

#pragma once
#include "../core.hpp"
namespace wl{
struct CatalogEntry{QString name,role;int shard=-1,group=-1,expert=-1;};
struct CatalogGroup{QString scope,label;int ordinal=-1,count=0;};
struct CatalogData{QString filename,indexHash,mapHash;U64 fileBytes=0,declaredBytes=0;bool hasDeclared=false;
    QStringList shards;QVector<CatalogGroup>groups;QVector<CatalogEntry>entries;QVector<int>lexical;QVector<QVector<int>>perGroup;QHash<QString,int>byName;QHash<U64,QVector<int>>cells;QMap<QString,int>roles;int largestCell=0;};
inline U64 catalogCell(int g,int s){return (U64(quint32(g))<<32)|quint32(s);}
CatalogData readCatalog(const QString&,const Progress&progress={});
QPair<int,int> catalogPrefix(const CatalogData&,const QString&);
QJsonObject catalogSummary(const CatalogData&,const QString&exactName={});
}

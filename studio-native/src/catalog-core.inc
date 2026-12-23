namespace{
// Special-purpose bounded reader: a huge weight_map is not copied into a Qt JSON DOM.
class MapReader{
    const QByteArray&b;int p=0;
public:explicit MapReader(const QByteArray&bytes):b(bytes){}
    int pos()const{return p;}
    void space(){while(p<b.size()&&(b[p]==' '||b[p]=='\t'||b[p]=='\n'||b[p]=='\r'))++p;}
    bool take(char c){space();if(p<b.size()&&b[p]==c){++p;return true;}return false;}
    void need(char c){require(take(c),"Malformed catalog index at byte "+QString::number(p));}
    QString string(int max){
        space();require(p<b.size()&&b[p]=='"',"Expected catalog string");int begin=++p;bool escaped=false;
        while(p<b.size()){unsigned char ch=b[p++];require(ch>=32,"Control byte in catalog string");if(ch=='"')break;
            if(ch=='\\'){escaped=true;require(p<b.size(),"Truncated catalog escape");++p;}
            require(p-begin<=6*max,"Oversized catalog string");}
        require(p>begin&&p<=b.size()&&b[p-1]=='"',"Unterminated catalog string");QByteArray raw=b.mid(begin,p-begin-1);QString s;
        if(!escaped){s=QString::fromUtf8(raw);require(s.toUtf8()==raw,"Invalid UTF-8 in catalog");}
        else{QJsonParseError err;auto d=QJsonDocument::fromJson("[\""+raw+"\"]",&err);require(err.error==QJsonParseError::NoError&&d.isArray()&&d.array().size()==1&&d.array()[0].isString(),"Invalid escaped catalog name");s=d.array()[0].toString();}
        require(!s.isEmpty()&&s.size()<=max,"Empty or oversized catalog name");for(auto c:s)require(c.unicode()>=32&&c.unicode()!=127,"Control character in catalog name");return s;
    }
    QJsonObject metadata(){space();int begin=p;need('{');int depth=1;bool quote=false,esc=false;
        while(depth&&p<b.size()){require(p-begin<=65536,"Index metadata exceeds 64 KiB");char c=b[p++];if(quote){if(esc)esc=false;else if(c=='\\')esc=true;else if(c=='"')quote=false;}else if(c=='"')quote=true;else if(c=='{')++depth;else if(c=='}')--depth;}
        require(!depth&&!quote,"Unterminated catalog metadata");return object(b.mid(begin,p-begin));}
    bool ended(){space();return p==b.size();}
};
}
CatalogData readCatalog(const QString&path,const Progress&pg){
    QFile file(path);require(file.open(QIODevice::ReadOnly)&&file.size()>0&&file.size()<=96*qint64(MiB),"Catalog input must be a local JSON index of at most 96 MiB");
    auto raw=file.readAll();require(raw.size()==file.size(),"Short catalog read");MapReader r(raw);CatalogData c;c.filename=QFileInfo(path).fileName();c.fileBytes=U64(raw.size());c.indexHash=digest(raw);
    QHash<QString,int> shards;QSet<QString>folded;QMap<QPair<int,int>,int>groups;QSet<QString>rootKeys;QJsonObject meta;QVector<QPair<int,int>>entryGroups;
    static const QRegularExpression safe("^[A-Za-z0-9][A-Za-z0-9._-]{0,190}\\.safetensors$");r.need('{');bool first=true;
    while(!r.take('}')){if(!first)r.need(',');first=false;auto key=r.string(40);require(!rootKeys.contains(key),"Duplicate catalog field");rootKeys.insert(key);r.need(':');
        if(key=="metadata"){meta=r.metadata();continue;}require(key=="weight_map","Unsupported catalog root field: "+key);r.need('{');bool initial=true;
        while(!r.take('}')){if(!initial)r.need(',');initial=false;int n=c.entries.size();require(n<600000,"Catalog limit: 600,000 descriptors");if(!(n&511))report(pg,"Indexing catalog names (no shard opened)",r.pos(),raw.size());
            auto name=r.string(1024);require(name!="__metadata__"&&!c.byName.contains(name),"Duplicate or reserved tensor name: "+name);r.need(':');auto shard=r.string(204);auto it=shards.constFind(shard);int si;
            if(it==shards.cend()){require(shards.size()<512&&!folded.contains(shard.toCaseFolded())&&safe.match(shard).hasMatch(),"Invalid, ambiguous or excessive catalog shard name");folded.insert(shard.toCaseFolded());si=c.shards.size();c.shards<<shard;shards.insert(shard,si);}else si=it.value();
            Tensor t;t.name=name;classifyTensor(t);int side=t.scope=="Language layer"?0:t.scope=="Encoder block"?1:t.scope=="Decoder block"?2:t.scope=="Auxiliary"?3:4;QPair<int,int> group{side,t.layer};
            require(groups.contains(group)||groups.size()<8192,"Catalog exceeds 8,192 scoped groups");groups[group]=0;entryGroups<<group;
            c.byName.insert(name,n);c.entries.append({name,t.role,si,-1,t.expert});++c.roles[t.role];
        }}
    require(r.ended()&&rootKeys.contains("weight_map")&&!c.entries.isEmpty(),"Missing or incomplete weight_map");if(meta.contains("total_size")){c.hasDeclared=true;c.declaredBytes=integer(meta["total_size"],0,MaxExactJson,"total_size");}
    const QStringList scope{"Language layer","Encoder block","Decoder block","Auxiliary","Non-layer"};
    for(auto it=groups.begin();it!=groups.end();++it){auto k=it.key();it.value()=c.groups.size();const auto s=scope[k.first];c.groups.append({s,k.second>=0?s+" "+QString::number(k.second):s,k.second,0});}
    const auto prior=c.shards;c.shards.sort(Qt::CaseSensitive);QVector<int>map;for(auto&s:prior)map<<c.shards.indexOf(s);
    for(int i=0;i<c.entries.size();++i){auto&e=c.entries[i];e.group=groups[entryGroups[i]];e.shard=map[e.shard];++c.groups[e.group].count;auto&v=c.cells[catalogCell(e.group,e.shard)];v<<i;c.largestCell=qMax(c.largestCell,v.size());}
    auto ordered=c.byName.keys();std::sort(ordered.begin(),ordered.end());QCryptographicHash normalized(QCryptographicHash::Sha256);int seen=0;
    for(const auto&name:ordered){if(!(seen++&2047))report(pg,"Verifying catalog membership",seen,ordered.size());auto&e=c.entries[c.byName.value(name)];normalized.addData(name.toUtf8());normalized.addData("\0",1);normalized.addData(c.shards[e.shard].toUtf8());normalized.addData("\n",1);}
    c.mapHash=QString::fromLatin1(normalized.result().toHex());require(U64(file.size())==c.fileBytes&&hashSegment(file,0,c.fileBytes,nullptr,nullptr,pg,"Rechecking catalog index")==c.indexHash,"Index changed; reopen");return c;
}
QJsonObject catalogSummary(const CatalogData&c,const QString&name){
    QJsonArray groups;for(const auto&g:c.groups)groups.append(QJsonObject{{"scope",g.scope},{"ordinal",g.ordinal<0?QJsonValue(QJsonValue::Null):QJsonValue(g.ordinal)},{"names",g.count}});
    QJsonObject roles;for(auto i=c.roles.cbegin();i!=c.roles.cend();++i)roles[i.key()]=i.value();
    QJsonObject out{{"schema","weightlab.index-catalog/1"},{"indexSHA256",c.indexHash},{"membershipSHA256",c.mapHash},{"namedTensors",c.entries.size()},{"shards",QJsonArray::fromStringList(c.shards)},{"groups",groups},{"nameDerivedRoles",roles},{"indexDeclaredBytes",c.hasDeclared?QJsonValue(QString::number(c.declaredBytes)):QJsonValue(QJsonValue::Null)},{"weightsRead",false},{"evidence","Index membership only. No shard is opened. Shapes, per-tensor sizes, dtypes, weights and inference are unavailable."}};
    if(!name.isEmpty()){auto it=c.byName.constFind(name);require(it!=c.byName.cend(),"No exact catalog tensor name");auto&e=c.entries[it.value()];out["selection"]=QJsonObject{{"name",name},{"shard",c.shards[e.shard]},{"scopedGroup",c.groups[e.group].label},{"nameDerivedRole",e.role},{"nameDerivedExpert",e.expert<0?QJsonValue(QJsonValue::Null):QJsonValue(e.expert)}};}return out;
}

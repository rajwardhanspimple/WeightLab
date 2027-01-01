// Local report = a record of a caller's experiment, never a rerun or
// authentication of the source model, dataset, or score provenance.
EvidenceReport readEvidence(const QString&path){
    QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));
    require(f.size()>0&&f.size()<=8*qint64(MiB),"Evidence report exceeds the 8 MiB local limit");const QByteArray raw=f.readAll();auto root=object(raw);
    require(root["format"]=="weightlab.expert-eval-report.v1"&&root["evidence"]=="model-output"&&root["status"]=="scored","Expected a scored WeightLab v1 model-output evaluation report");
    auto exp=root["experiment"].toObject(),quality=root["quality"].toObject(),id=root["identityControl"].toObject(),unc=quality["uncertainty"].toObject();
    require(quality["kind"]=="causal-target-logprobs","Only paired causal log-probability reports are supported; other score kinds are not guessed");
    require(quality["gainUnit"]=="nats per scored token (reference NLL minus treatment NLL)","Unsupported or ambiguous causal gain units");
    auto txt=[](const QJsonValue&v,int n){require(v.isString()&&!v.toString().isEmpty()&&v.toString().size()<=n,"Missing or oversized evidence label");return v.toString();};
    auto num=[](const QJsonValue&v){require(v.isDouble()&&std::isfinite(v.toDouble()),"Invalid numeric report value");return v.toDouble();};
    EvidenceReport r;r.reportFileHash=digest(raw);r.filename=QFileInfo(path).fileName();r.dataset=txt(exp["dataset"].toObject()["id"],200);r.runtime=txt(exp["runtime"].toObject()["id"],200);
    r.provenance=txt(exp["provenance"],420);r.inputHash=hexHash(exp["inputSha256"]);r.method=txt(unc["method"],300);r.confidence=num(unc["confidence"]);
    require(r.confidence>0&&r.confidence<1&&id["passed"].isBool()&&unc["multiplicityAdjusted"].isBool(),"Missing uncertainty or control status");
    r.adjusted=unc["multiplicityAdjusted"].toBool();r.identity=id["passed"].toBool();
    bool identityAvailable=true;
    if(id.contains("available")){require(id["available"].isBool(),"Invalid identity control availability");identityAvailable=id["available"].toBool();require(identityAvailable||!r.identity,"Identity control cannot pass when marked unavailable");}
    const auto controlGroups=integer(id["groups"],1,10000000,"identity groups"),mismatches=integer(id["mismatchingGroups"],0,controlGroups,"identity mismatches");
    require(!r.identity||mismatches==0,"Inconsistent passed identity control with mismatching groups");
    auto summary=[&](const QString&name,const QJsonObject&o){
        EvidenceSlice v;v.name=name;v.groups=int(integer(o["independentGroups"],1,10000000,"independent groups"));v.tokens=integer(o["scoredTokens"],1,MaxExactJson,"scored tokens");
        auto arms=o["arms"].toObject();require(arms.size()>=2&&arms.size()<=12,"Unsupported arm count");
        for(auto it=arms.begin();it!=arms.end();++it){require(it.key().size()<=120,"Arm label too long");auto ob=it.value().toObject();double nll=num(ob["meanNll"]),pp=num(ob["perplexity"]);require(nll>=0&&pp>=1,"Invalid NLL/perplexity range");
            require(std::abs(std::log(pp)-nll)<=1e-11*qMax(1.0,nll),"Perplexity conflicts with reported mean NLL in "+name+": "+it.key());
            v.arms[it.key()]={nll,pp};}
        require(v.arms.contains("baseline")&&(!identityAvailable||v.arms.contains("identity")),"Missing baseline or identity arm");
        const auto items=o["contrasts"].toArray();require(!items.isEmpty()&&items.size()<=20,"Unsupported contrast count");
        for(const auto&item:items){auto c=item.toObject();EvidenceContrast k;k.treatment=txt(c["treatment"],120);k.reference=txt(c["reference"],120);
            require(v.arms.contains(k.treatment)&&v.arms.contains(k.reference)&&k.treatment!=k.reference,"Contrast references absent or duplicate arm");
            k.gain=num(c["gain"]);const double ref=v.arms[k.reference].first,trt=v.arms[k.treatment].first;
            const double tol=1e-12+32*std::numeric_limits<double>::epsilon()*qMax(1.,qMax(std::abs(ref),std::abs(trt)));
            require(std::abs(k.gain-(ref-trt))<=tol,"Contrast gain conflicts with the reported arm NLLs in "+name+": "+k.treatment+" / "+k.reference);
            k.reason=c["limitation"].isString()?txt(c["limitation"],420):QString();
            auto ci=c["confidenceInterval"];if(ci.isArray()){auto a=ci.toArray();require(a.size()==2,"Expected two confidence interval bounds");k.low=num(a[0]);k.high=num(a[1]);require(k.low<=k.high,"Reversed confidence interval");k.hasInterval=true;}
            else require(ci.isNull(),"Missing confidence interval status");
            v.contrasts<<k;}
        return v;
    };
    r.slices<<summary("All holdout groups",quality["overall"].toObject());const auto domains=quality["domains"].toArray();
    require(domains.size()<=128,"Too many report domains");QSet<QString>names;
    for(const auto&item:domains){auto d=item.toObject();auto n=txt(d["domain"],160);require(!names.contains(n),"Duplicate evidence domain");names.insert(n);r.slices<<summary(n,d);}
    if(root["internalDiagnostics"].isObject()){try{r.routes=observedRoutes(root,r);}catch(const Error&e){r.routeError=QString::fromUtf8(e.what());}}
    else if(root.contains("internalDiagnostics")&&!root["internalDiagnostics"].isNull())r.routeError="Malformed routing diagnostics; expected an object.";
    if(root.contains("checkpointProvenance")&&!root["checkpointProvenance"].isNull()){
        require(root["checkpointProvenance"].isObject(),"Malformed checkpointProvenance; expected an object");
        auto cp=root["checkpointProvenance"].toObject();
        require(hexHash(cp["datasetSha256"])==r.inputHash,"checkpointProvenance.datasetSha256 conflicts with experiment.inputSha256");
        auto checkCp=[&](const QJsonValue&v,const QString&who){
            require(v.isObject(),"Missing "+who+" checkpoint provenance");auto o=v.toObject();hexHash(o["configSha256"]);
            if(o.contains("shardIndexSha256")&&!o["shardIndexSha256"].isNull())hexHash(o["shardIndexSha256"]);
            require(o["shardHashes"].isObject()&&!o["shardHashes"].toObject().isEmpty(),"Missing "+who+" shardHashes");
            auto sh=o["shardHashes"].toObject();for(auto it=sh.begin();it!=sh.end();++it){require(!it.key().isEmpty()&&!it.key().contains(".."),"Invalid shard filename");hexHash(it.value());}
        };
        checkCp(cp["baseline"],"baseline");checkCp(cp["candidate"],"candidate");r.checkpointProvenance=cp;
    }
    if(root.contains("layerTelemetry")&&!root["layerTelemetry"].isNull()){
        require(root["layerTelemetry"].isArray(),"Malformed layerTelemetry; expected an array");
        auto arr=root["layerTelemetry"].toArray();QSet<int> seenLayers;
        for(const auto&item:arr){
            require(item.isObject(),"Malformed layerTelemetry entry");auto lt=item.toObject();
            int layerIdx=int(integer(lt["layerIndex"],0,100000,"layerTelemetry layerIndex"));
            require(!seenLayers.contains(layerIdx),"Duplicate layerIndex in layerTelemetry");seenLayers.insert(layerIdx);
            int ec=int(integer(lt["expertCount"],1,4096,"layerTelemetry expertCount"));
            integer(lt["topK"],1,ec,"layerTelemetry topK");
            if(lt.contains("routingFrequencies")&&!lt["routingFrequencies"].isNull()){
                require(lt["routingFrequencies"].isArray()&&lt["routingFrequencies"].toArray().size()==ec,"layerTelemetry routingFrequencies length mismatch");
                for(const auto&fv:lt["routingFrequencies"].toArray()){double f=num(fv);require(f>=0&&f<=1.000001,"Invalid routing frequency");}
            }
            require(lt["activationSummary"].isObject(),"Missing layerTelemetry activationSummary");
            auto act=lt["activationSummary"].toObject();
            require(num(act["meanOutputRms"])>=0&&num(act["baseOutputRms"])>=0&&num(act["meanKlDivergence"])>=0,"Invalid layerTelemetry activationSummary");
            num(act["meanCosineSimilarity"]);
        }
        r.layerTelemetry=arr;
    }
    return r;
}

// Read imported summary counters only. Per-token routes are not reconstructed.
QJsonObject observedRoutes(const QJsonObject&root,const EvidenceReport&report){
    const auto trace=root["internalDiagnostics"].toObject(),exp=root["experiment"].toObject(),target=exp["target"].toObject();
    require(!trace.isEmpty(),"No recorded routing diagnostics in this report");
    const int count=int(integer(trace["expertCount"],2,4096,"expert count")),k=int(integer(trace["topK"],1,count,"top K"));
    const int layer=int(integer(trace["layer"],0,100000,"trace layer")),slot=int(integer(trace["targetSlot"],0,count-1,"target slot"));
    require(integer(target["layer"],0,100000,"experiment layer")==U64(layer)&&integer(target["slot"],0,count-1,"experiment slot")==U64(slot),"Recorded routing target conflicts with experiment");
    auto eq=[](const QJsonValue&v,double expected,const QString&what){require(v.isDouble()&&std::isfinite(v.toDouble())&&std::abs(v.toDouble()-expected)<=1e-11*qMax(1.,std::abs(expected)),"Recorded routing "+what+" conflicts with counts");};
    auto nn=[](U64 n){return QJsonValue(double(n));};QJsonArray slices;QVector<QJsonObject> all;QMap<QString,QJsonObject> byDomain;
    require(trace["overall"].isObject()&&trace["domains"].isArray(),"Missing overall or domain routing diagnostics");
    for(const auto&v:trace["domains"].toArray()){auto o=v.toObject();const QString n=o["domain"].toString();require(!n.isEmpty()&&!byDomain.contains(n),"Duplicate or missing routing domain");byDomain[n]=o;}
    require(integer(root["identityControl"].toObject()["groups"],1,10000000,"identity groups")==U64(report.slices.first().groups),"Identity and routing groups differ");
    require(byDomain.size()==report.slices.size()-1,"Routing and quality domains differ");
    for(int j=0;j<report.slices.size();++j){
        const auto&s=report.slices[j];if(j)require(byDomain.contains(s.name),"Routing domain missing from holdout");
        const auto o=j?byDomain.value(s.name):trace["overall"].toObject();const auto arms=o["arms"].toObject();
        U64 pos=integer(o["routePositions"],1,1000000000,"route positions"),groups=integer(o["independentGroups"],1,pos,"route groups"),capacity=pos*U64(k);
        require(groups==U64(s.groups)&&arms.keys()==s.arms.keys(),"Routing groups or arms conflict with quality slice");
        QJsonObject outArms;
        for(auto it=arms.begin();it!=arms.end();++it){const auto a=it.value().toObject();
            const U64 sum=integer(a["assignments"],0,capacity,"route assignments"),occ=integer(a["occupiedExperts"],0,count,"occupied experts"),
                      n=integer(a["targetPositions"],0,pos,"target positions"),miss=integer(a["unfilledSlots"],0,capacity,"unfilled slots"),
                      partial=integer(a["unfilledPositions"],0,pos,"unfilled positions");
            require(miss==capacity-sum&&partial<=miss&&miss<=partial*U64(k)&&sum>=n&&occ<=sum&&sum<=occ*pos&&((sum==0)==(occ==0)),"Inconsistent routing assignment totals");
            const U64 others=occ-(n&&occ?1:0);require((!n||occ>0)&&others<=U64(count-1)&&sum-n>=others&&sum-n<=others*pos&&(occ>=U64(k)||partial==pos),"Infeasible occupied routing slots");
            eq(a["targetTokenOccupancy"],double(n)/pos,"target position fraction");
            if(sum)eq(a["targetAssignmentShare"],double(n)/sum,"target assignment share");else require(a["targetAssignmentShare"].isNull(),"Empty assignment share must be null");
            const bool full=a.contains("assignmentsByExpert");require(j||full,"Overall routing histogram is missing");
            QJsonObject z{{"assignments",nn(sum)},{"targetCount",nn(n)},{"occupiedExperts",nn(occ)},{"unfilledSlots",nn(miss)},{"unfilledPositions",nn(partial)},{"perExpertAvailable",full}};
            if(full){auto xs=a["assignmentsByExpert"].toArray();require(a["assignmentsByExpert"].isArray()&&xs.size()==count,"Wrong routing histogram length");
                U64 total=0,used=0,peak=0;double h=0;
                for(auto v:xs){const U64 x=integer(v,0,pos,"expert position count");total+=x;used+=x>0;peak=qMax(peak,x);if(x&&sum){double p=double(x)/sum;h-=p*std::log(p);}}
                require(total==sum&&used==occ&&integer(xs[slot],0,pos,"selected target")==n,"Routing histogram conflicts with assignment, occupancy or target totals");
                if(sum){eq(a["normalizedLoadEntropy"],h/std::log(double(count)),"entropy");eq(a["peakToMeanLoad"],double(peak)*count/sum,"peak load");}
                else require(a["normalizedLoadEntropy"].isNull()&&a["peakToMeanLoad"].isNull(),"Empty load measures must be null");
                z["counts"]=xs;
            }
            outArms[it.key()]=z;
        }
        if(report.identity&&root["identityControl"].toObject()["orderedRoutesAndChoiceWinnersMustMatchExactly"].toBool())
            require(outArms["baseline"]==outArms["identity"],"Passed ordered-route identity conflicts with routing counters");
        QJsonObject z{{"scope",s.name},{"groups",nn(groups)},{"routePositions",nn(pos)},{"scoredTokensPerArm",nn(s.tokens)},{"arms",outArms}};
        all<<z;
    }
    if(all.size()>1){const auto total=all.first();for(auto key:{"groups","routePositions","scoredTokensPerArm"}){U64 v=0;for(int j=1;j<all.size();++j)v+=U64(all[j][key].toDouble());require(v==U64(total[key].toDouble()),"Routing domain denominators do not sum to overall");}
        const auto overallArms=total["arms"].toObject();for(const auto&name:overallArms.keys()){const auto totalArm=overallArms[name].toObject();
            for(auto key:{"assignments","targetCount","unfilledSlots","unfilledPositions"}){U64 v=0;for(int j=1;j<all.size();++j)v+=U64(all[j]["arms"].toObject()[name].toObject()[key].toDouble());require(v==U64(totalArm[key].toDouble()),"Routing domain counters do not sum to overall");}
            QVector<U64> totals(count);bool complete=true;U64 largestDomain=0,missingSupports=0,targetDomainsUnknown=0;
            for(int j=1;j<all.size();++j){auto a=all[j]["arms"].toObject()[name].toObject();const U64 used=U64(a["occupiedExperts"].toDouble());largestDomain=qMax(largestDomain,used);
                if(!a["perExpertAvailable"].toBool()){complete=false;missingSupports+=used;targetDomainsUnknown+=a["targetCount"].toDouble()>0;continue;}
                auto xs=a["counts"].toArray();for(int i=0;i<count;++i)totals[i]+=U64(xs[i].toDouble());}
            const U64 overallUsed=U64(totalArm["occupiedExperts"].toDouble()),knownSupport=U64(std::count_if(totals.cbegin(),totals.cend(),[](U64 n){return n>0;}));
            const U64 repeatedTarget=targetDomainsUnknown?targetDomainsUnknown-(totals[slot]==0?1:0):0;
            require(largestDomain<=overallUsed&&knownSupport<=overallUsed&&overallUsed<=knownSupport+missingSupports-repeatedTarget,"Routing domain occupied-expert supports cannot form the overall union");
            auto hist=totalArm["counts"].toArray();for(int i=0;i<count;++i)require(complete?totals[i]==U64(hist[i].toDouble()):totals[i]<=U64(hist[i].toDouble()),"Routing domain expert counts conflict with overall");
        }
    }
    for(auto s:all){if(!report.identity)s["arms"]=QJsonObject{{"baseline",s["arms"].toObject()["baseline"]}};slices.append(s);}
    return {{"schema","weightlab.imported-routing/1"},{"source","Imported reported assignments; not rerun or independently authenticated."},{"dataset",report.dataset},{"reportFileSHA256",report.reportFileHash},{"reportedInputSHA256",report.inputHash},{"identityPassed",report.identity},{"layer",layer},{"targetSlot",slot},{"topK",k},{"expertCount",count},{"slices",slices},{"limit","Aggregate counts, not per-token order, causality, or model quality."}};
}

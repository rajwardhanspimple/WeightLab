namespace {
QJsonObject cohortInputs(const QString&path){
    QFile f(path);require(f.open(QIODevice::ReadOnly)&&f.size()>0&&f.size()<=32768,"Choose the bundled preregistered article input manifest");auto raw=f.readAll();
    // Only line-ending conversion is allowed, for explicitly supported Windows checkouts.
    const auto canonical=QByteArray(raw).replace("\r\n","\n");
    require(digest(canonical)=="ec9c8af8d068fa0a67164aae590fa04722354061bfc06aafd7cafb0070d12a95","Cohort manifest is not the pinned pre-score ledger");
    auto q=object(canonical);require(q["schema"]=="weightlab.foreign-article-cohort/1"&&q["groups"].toArray().size()==24&&q["addSpecialTokens"]==false,"Unsupported cohort schema");
    q["canonicalInputSHA256"]=digest(canonical);q["actualInputFileSHA256"]=digest(raw);return q;
}
}
QJsonObject runForeignCohort(const QString&index,const QString&source,const QString&ledger,const Progress&pg){
    auto design=cohortInputs(ledger);const auto article=design["groups"].toArray();const auto donor=captureForeignTrial(source,pg);const auto src=pinScoreSource(index,pg);
    const QVector<TokenArm> arms{TokenArm::Original,TokenArm::Identity,TokenArm::ProjectedEven,TokenArm::ProjectedOdd};
    QJsonArray completed;QVector<double> even,odd;double sum[4]{0,0,0,0};int exposedArticles=0,direct=0,causal=0;const int groupSize=4;
    for(int first=0;first<article.size();first+=groupSize){QVector<QVector<int>> ids;for(int j=0;j<groupSize;j++){auto g=article[first+j].toObject();require(g["eligibleOrdinal"]==25+first+j,"Unexpected article order");QVector<int> v;for(auto t:g["tokenIds"].toArray())v<<t.toInt(-1);require(v.size()==4,"Expected four literal article IDs");ids<<v;}
        const Progress progress=pg?Progress([&](const QString&phase,U64 a,U64 b){return pg(QString("Articles %1–%2 of 24 · %3").arg(first+1).arg(first+groupSize).arg(phase),a,b);}):Progress{};
        QVector<QJsonArray> mixes;const auto runs=forwardGroups(src,ids,true,progress,arms,nullptr,0,nullptr,&donor.weights,&mixes);require(runs.size()==groupSize*4&&mixes.size()==groupSize,"Incomplete independent article batch");
        for(int j=0;j<groupSize;j++){const auto trial=foreignTrialReceipt(src,donor,ids[j],runs.mid(j*4,4),mixes[j],false);const auto out=trial["arms"].toArray();double means[4]{0,0,0,0};int used=0,ever=0;
            for(int k=0;k<4;k++){const auto a=out[k].toObject();sum[k]+=a["meanNLL"].toDouble();for(auto v:a["positions"].toArray()){const auto o=v.toObject();means[k]+=o["deltaNLL"].toDouble()/3.;if(k==0){used+=o["l0TargetSelectedHere"].toBool();ever+=o["l0TargetSelectedInPrefix"].toBool();}}}
            even<<means[2];odd<<means[3];exposedArticles+=(used>0);direct+=used;causal+=ever;auto row=article[first+j].toObject();row["evenArticleMeanDeltaNLL"]=means[2];row["oddArticleMeanDeltaNLL"]=means[3];row["directTargetUses"]=used;row["causallyExposedPositions"]=ever;row["trial"]=trial;completed<<row;}
        report(pg,"Completed independent article batch",first+groupSize,24);
    }
    const auto stats=pairedArticleStats(even,odd);QJsonArray averages;for(int k=0;k<4;k++)averages<<sum[k]/24;
    return {{"schema","weightlab.foreign-article-cohort-result/1"},{"canonicalInputSHA256",design["canonicalInputSHA256"]},{"actualInputFileSHA256",design["actualInputFileSHA256"]},{"selectedArticleSetSHA256",design["selectedArticleSetSHA256"]},{"datasetSHA256",design["datasetSHA256"]},{"tokenizerJSONSHA256",design["tokenizerJSONSHA256"]},{"bootstrap",design["bootstrap"]},{"articleCount",24},{"targetCount",72},{"armOrder",QJsonArray{"original","identity","even-crop","odd-crop"}},{"meanArticleNLL",averages},{"even",stats.even},{"odd",stats.odd},{"exposedArticles",exposedArticles},{"directlyExposedPositions",direct},{"causallyExposedPositions",causal},{"identityAllExact",true},{"noExposureChecksExact",true},{"training",false},{"canStage",false},{"articles",completed},{"scope","24 predeclared separate article openings. Three known targets per article; higher delta NLL is worse. Both fixed maps and all unexposed articles are retained. Bootstrap intervals resample articles, not tokens. Not a whole corpus, independent pretraining holdout, or general quality claim."}};
}

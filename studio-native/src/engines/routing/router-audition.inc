namespace {
QJsonArray fixedRouterAudition(QFile&src,const Tensor&rt,const Binding&b,int a,int other,const Progress&pg){
    require(U64(b.hidden)*U64(b.count)<=2097152,"Router audition exceeds 2,097,152 coefficient budget");const int width=b.hidden,E=b.count,top=b.source["topK"].toInt();
    const auto raw=exact(src,rt.offset,rt.bytes);QVector<double>w(width*E);for(int j=0;j<w.size();++j){if(!(j&65535))report(pg,"Reading router diagnostics",j,w.size());w[j]=decode(reinterpret_cast<const uchar*>(raw.constData()+j*rt.unitBytes),rt.dtype);require(std::isfinite(w[j]),"Router contains non-finite coefficients");}
    auto selected=[&](const QVector<double>&s){QVector<int> ids;for(int k=0;k<E;++k)ids<<k;std::sort(ids.begin(),ids.end(),[&](int x,int y){return s[x]==s[y]?x<y:s[x]>s[y];});
        double mx=s[ids[0]],sum=0;for(int k=0;k<top;++k)sum+=std::exp(s[ids[k]]-mx);
        QJsonArray chosen;for(int k=0;k<top;++k)chosen.append(QJsonObject{{"slot",ids[k]},{"weight",std::exp(s[ids[k]]-mx)/sum}});
        return QJsonObject{{"topK",chosen},{"boundaryTie",top<E&&s[ids[top-1]]==s[ids[top]]},{"scoreA",s[a]},{"scoreB",s[other]}};};
    const QStringList names{"Zero control","First coordinate","Last coordinate","Centered periodic"};QJsonArray result;
    for(int q=0;q<4;++q){QVector<double>s(E);for(int k=0;k<E;++k){double sum=0;for(int j=0;j<width;++j){const double x=q==0?0:q==1?double(j==0):q==2?double(j==width-1):double((j*7+3)%17-8)/8.;sum+=w[k*width+j]*x;}s[k]=sum;}
        auto pred=s;std::swap(pred[a],pred[other]);result.append(QJsonObject{{"probe",names[q]},{"before",selected(s)},{"projectedAfter",selected(pred)}});}
    return result;
}
}

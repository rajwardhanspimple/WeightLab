#pragma once
#include "../../core.hpp"
#include <algorithm>
#include <cmath>
namespace wl {
inline QStringList policyContrastKeys(){return {"evenOffset","oddOffset","routerOnly","evenInteraction","oddInteraction","evenNatural","oddNatural"};}
inline QJsonObject policyCohortStatistics(const QJsonArray&groups){
    const int n=13,B=20000;auto keys=policyContrastKeys();require(groups.size()==n,"Expected exactly 13 predeclared articles");QVector<QVector<double>> values(keys.size()),samples(keys.size());QVector<double> sums(keys.size());for(auto&x:samples)x.reserve(B);
    for(auto g:groups){auto source=g.toObject()["articleMeanDeltaNLL"].toObject();for(int k=0;k<keys.size();k++){auto v=source.value(keys[k]);require(v.isDouble()&&std::isfinite(v.toDouble()),"Missing or invalid article-level paired change");values[k]<<v.toDouble();sums[k]+=v.toDouble();}}
    quint32 s=20261224;const quint64 max=(quint64(1)<<32)-1,limit=max-max%n;
    for(int b=0;b<B;b++){QVector<double> draw(keys.size());for(int j=0;j<n;j++){do{s^=s<<13;s^=s>>17;s^=s<<5;}while(s>limit);const int i=int(s%n);for(int k=0;k<keys.size();k++)draw[k]+=values[k][i];}for(int k=0;k<keys.size();k++)samples[k]<<draw[k]/n;}
    QJsonObject out;for(int k=0;k<keys.size();k++){auto&xs=samples[k];std::sort(xs.begin(),xs.end());auto q=[&](double p){double u=(B-1)*p;int i=int(u);return xs[i]+(u-i)*(xs[qMin(B-1,i+1)]-xs[i]);};out[keys[k]]=QJsonObject{{"meanDeltaNLL",sums[k]/n},{"pairedArticlePercentile95",QJsonArray{q(.025),q(.975)}}};}return out;
}
}

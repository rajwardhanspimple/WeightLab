#pragma once
#include "../../core.hpp"
#include <cmath>
#include <algorithm>
namespace wl {
inline QJsonObject scoreVocab(const QVector<double>&logits,int target,bool include){
    require(target>=0&&target<logits.size()&&!logits.isEmpty(),"Unsupported target ID");double peak=*std::max_element(logits.cbegin(),logits.cend());double expSum=0;int rank=1;QVector<int>order;order.reserve(logits.size());for(int i=0;i<logits.size();i++){require(std::isfinite(logits[i]),"Nonfinite vocabulary logit");expSum+=std::exp(logits[i]-peak);order<<i;if(logits[i]>logits[target]||(logits[i]==logits[target]&&i<target))++rank;}const double lse=peak+std::log(expSum);const int k=qMin(5,order.size());std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];});QJsonArray top;for(int j=0;j<k;j++){const int i=order[j];top<<QJsonObject{{"id",i},{"logit",logits[i]},{"probability",std::exp(logits[i]-lse)}};}QJsonObject o{{"targetId",target},{"targetRank",rank},{"targetLogit",logits[target]},{"logNormalizer",lse},{"nll",lse-logits[target]},{"targetProbability",std::exp(logits[target]-lse)},{"top5",top}};if(include){QJsonArray a;for(auto x:logits)a<<x;o["logits"]=a;}return o;
}
}

#pragma once
#include "../../core.hpp"
#include <cmath>
namespace wl {
// Mathematical single causal-attention prefix, inference mode, no cache or padding.
struct CausalPrefixWeights{int h=0,qHeads=0,kvHeads=0;double eps=0,theta=0,embeddingMultiplier=0,attnScale=0,residualMultiplier=0;QVector<float> normBefore,normAfter,q,k,v,o;QVector<QVector<float>> embedRows;};
struct CausalPrefixResult{QVector<QVector<double>> residual,routerInput;QVector<QVector<QVector<double>>> probabilities;};
inline CausalPrefixResult causalPrefix(const CausalPrefixWeights&w,const Progress&pg={},const QVector<QVector<double>>&states={}){
    const int H=w.h,Q=w.qHeads,K=w.kvHeads,T=states.isEmpty()?w.embedRows.size():states.size();require(H>0&&H<=4096&&Q>0&&K>0&&Q%K==0&&H%Q==0&&H/Q%2==0&&T>=1&&T<=8,"Unsupported bounded causal head geometry");const int d=H/Q,kh=K*d;require(w.eps>0&&w.theta>0&&w.attnScale>0&&std::isfinite(w.embeddingMultiplier)&&std::isfinite(w.residualMultiplier)&&w.normBefore.size()==H&&w.normAfter.size()==H&&w.q.size()==H*H&&w.k.size()==kh*H&&w.v.size()==kh*H&&w.o.size()==H*H,"Incomplete bounded causal block");
    using Row=QVector<double>;using Rows=QVector<Row>;Rows input,qs,ks,vs;CausalPrefixResult out;
    auto norm=[&](const Row&x,const QVector<float>&gain){double sq=0;for(double v:x)sq+=v*v;double inv=1/std::sqrt(sq/x.size()+w.eps);Row r(H);for(int j=0;j<H;j++)r[j]=x[j]*inv*gain[j];return r;};
    auto mv=[&](const QVector<float>&a,const Row&x){const int n=a.size()/x.size();Row v(n);for(int i=0;i<n;i++){double s=0;const auto row=a.constData()+i*x.size();for(int j=0;j<x.size();j++)s+=row[j]*x[j];v[i]=s;}return v;};
    auto rotate=[&](Row&v,int groups,int position){for(int g=0;g<groups;g++)for(int j=0;j<d/2;j++){double a=position/std::pow(w.theta,2.*j/d),c=std::cos(a),s=std::sin(a);int ix=g*d+j;double left=v[ix],right=v[ix+d/2];v[ix]=left*c-right*s;v[ix+d/2]=right*c+left*s;}};
    for(int t=0;t<T;t++){if(pg)require(pg("Normalize and rotate token projections",t,T),"Cancelled");Row x(H);if(states.isEmpty()){require(w.embedRows[t].size()==H,"Wrong embedding width");for(int j=0;j<H;j++)x[j]=w.embedRows[t][j]*w.embeddingMultiplier;}else{require(states[t].size()==H,"Wrong residual width");x=states[t];}input<<x;auto v=norm(x,w.normBefore),q=mv(w.q,v),k=mv(w.k,v);rotate(q,Q,t);rotate(k,K,t);qs<<q;ks<<k;vs<<mv(w.v,v);}
    for(int t=0;t<T;t++){if(pg)require(pg("Causal grouped-query attention",t,T),"Cancelled");Rows heads;Row concat(H,0);for(int q=0;q<Q;q++){const int kv=q/(Q/K);Row p(t+1);for(int a=0;a<=t;a++){double z=0;for(int i=0;i<d;i++)z+=qs[t][q*d+i]*ks[a][kv*d+i];p[a]=z*w.attnScale;}const double peak=*std::max_element(p.cbegin(),p.cend());double sum=0;for(auto&x:p){x=std::exp(x-peak);sum+=x;}for(auto&x:p)x/=sum;for(int a=0;a<=t;a++)for(int j=0;j<d;j++)concat[q*d+j]+=p[a]*vs[a][kv*d+j];heads<<p;}auto projected=mv(w.o,concat);for(int j=0;j<H;j++)projected[j]=input[t][j]+w.residualMultiplier*projected[j];out.residual<<projected;out.routerInput<<norm(projected,w.normAfter);out.probabilities<<heads;}
    return out;
}
}

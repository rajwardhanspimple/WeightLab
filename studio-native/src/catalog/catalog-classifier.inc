// Fast path for a common *complete* stored-name grammar. Never infer an
// operator from dimensions, substrings or a partial match.
namespace {
bool quickStoredExpert(Tensor&t){
    const auto&s=t.name;int i=0;
    auto literal=[&](const char*p){int at=i;while(*p){if(at>=s.size()||s[at].unicode()!=static_cast<unsigned char>(*p++))return false;++at;}i=at;return true;};
    auto ordinal=[&](int&n){if(i>=s.size()||s[i]<'0'||s[i]>'9')return false;n=0;do{int d=s[i].unicode()-'0';if(n>(std::numeric_limits<int>::max()-d)/10)return false;n=n*10+d;++i;}while(i<s.size()&&s[i]>='0'&&s[i]<='9');return true;};
    int layer,expert;if(!literal("language_model.model.layers.")||!ordinal(layer)||!literal(".block_sparse_moe.experts.")||!ordinal(expert)||!literal(".w")||i>=s.size()||s[i]<'1'||s[i]>'3')return false;
    ++i;if(!literal(".weight_"))return false;bool isScale=literal("scale");if((!isScale&&!literal("packed"))||i!=s.size())return false;
    t.layer=layer;t.expert=expert;t.scope="Language layer";t.role=isScale?"Scale":"Expert";t.roleEvidence=isScale?"Exact terminal scale/zero-point token":"Explicit routed-expert id or packed expert token";return true;
}
}

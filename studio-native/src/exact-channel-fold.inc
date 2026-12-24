// Disjoint pair folding with identical nonlinear activation rows. A finite double
// alone does not prove exact representability (e.g. 1 + 2^-100 rounds to 1).
bool exactDownSum(const uchar*a,const uchar*b,const QString&type,uchar*out){
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
    (void)a;(void)b;(void)type;(void)out;return false; // Unsafe reassociation invalidates TwoSum.
#else
    static_assert(std::numeric_limits<double>::is_iec559&&std::numeric_limits<double>::digits==53&&std::numeric_limits<float>::is_iec559&&std::numeric_limits<float>::digits==24);
    if(std::fegetround()!=FE_TONEAREST)return false;
    const double x=decode(a,type),y=decode(b,type);if(!std::isfinite(x)||!std::isfinite(y))return false;
    // Error-free TwoSum: inputs come from <=binary32, so no binary64 overflow/underflow.
    const double s=x+y,bv=s-x,residual=(x-(s-bv))+(y-bv);
    if(residual!=0.||std::abs(s)>double(std::numeric_limits<float>::max()))return false;
    const float f=float(s==0?0.:s);quint32 bits;std::memcpy(&bits,&f,sizeof bits);
    if(type=="F32")qToLittleEndian<quint32>(bits,out);
    else if(type=="BF16")qToLittleEndian<quint16>(bfloatWord(bits),out);
    else if(type=="F16")qToLittleEndian<quint16>(halfWord(bits),out);
    else return false;
    return std::isfinite(decode(out,type))&&decode(out,type)==s;
#endif
}
void foldIdenticalPairs(const QByteArray&gate,const QByteArray&up,const QByteArray&down,const QString&type,int n,int hidden,
                        QVector<bool>&drop,int&needed,WidthPlan&plan,const Progress&progress){
    const int unit=type=="F32"?4:2,row=hidden*unit;
    require(gate.size()==n*row&&up.size()==n*row&&down.size()==n*row,"Incomplete fold source planes");QHash<QByteArray,int> awaiting;
    const auto*cols=reinterpret_cast<const uchar*>(down.constData());
    for(int i=n-1;i>=0&&needed;--i){
        if(!(i&31))report(progress,"Checking duplicate activation pairs and exact column sums",n-1-i,n);
        if(drop[i])continue;
        QByteArray signature=gate.mid(i*row,row);signature.append(up.constData()+i*row,row);
        auto existing=awaiting.find(signature);if(existing==awaiting.end()){awaiting.insert(signature,i);continue;}
        const int j=existing.value();awaiting.erase(existing);bool valid=true;uchar encoded[4];
        for(int h=0;h<hidden;h++)if(!exactDownSum(cols+(h*n+i)*unit,cols+(h*n+j)*unit,type,encoded)){valid=false;break;}
        if(!valid)continue;
        drop[j]=true;plan.partner[i]=j;needed--;
        plan.folds<<QJsonObject{{"retainedSource",i},{"mergedSource",j},{"gateAndUp","both input rows byte-identical"},{"down","all pairwise coefficient sums exact in unchanged dtype"}};
    }
}

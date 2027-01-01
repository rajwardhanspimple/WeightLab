#include "engines/routing/router-bias.hpp"
#include <QtGui/QTextBlock>
#include <QtCore/QProcess>
#include <QtCore/QUuid>
#include <QtCore/QDir>
#include <QtCore/QJsonDocument>
#include <QtCore/QJsonArray>
#include <QtWidgets/QPlainTextEdit>
#include <QtWidgets/QFormLayout>
#include "engines/models/olmoe-shard-ids.hpp"
#include <QtWidgets/QTextBrowser>
#include <QtWidgets/QScrollBar>
#include "app/workflow-directory.hpp"
#include <QtWidgets/QMenu>
#include <QtWidgets/QShortcut>
#include <QtWidgets/QStackedWidget>
#include <QtWidgets/QGridLayout>
#include <QtWidgets/QComboBox>
#include <QtWidgets/QSpinBox>
#include <QtWidgets/QDialogButtonBox>
#include "inspection/exploded-layout.hpp"
#include "inspection/atlas-scope-layout.hpp"
#include <QtCore/QScopedValueRollback>
#include "studio.hpp"
#include "design-tokens.hpp"
#include "inspection/io-metrics.hpp"
#include "inspection/binary-page.hpp"
#include "app/workspace-scope.hpp"
#include "engines/routing/route-field.hpp"
#include "transfer-review.hpp"
#include <QtGui/QPainter>
#include <QtGui/QPainterPath>
#include <QtGui/QFont>
#include <QtGui/QPalette>
#include <QtGui/QKeySequence>
#include <QtGui/QLinearGradient>
#include <QtWidgets/QFrame>
#include <QtWidgets/QVBoxLayout>
#include <QtWidgets/QHBoxLayout>
#include <QtWidgets/QButtonGroup>
#include <QtWidgets/QSplitter>
#include <QtWidgets/QHeaderView>
#include <QtWidgets/QFileDialog>
#include <QtWidgets/QMessageBox>
#include <QtWidgets/QInputDialog>
#include <QtWidgets/QScrollArea>
#include <QtWidgets/QToolTip>
#include <QtGui/QClipboard>
#include <QtGui/QCloseEvent>
#include <QtGui/QResizeEvent>
#include <QtGui/QScreen>
#include <QtCore/QPointer>
#include <QtCore/QElapsedTimer>
#include <QtMath>
#include <algorithm>
#include <array>
#include <cmath>
namespace wl {
namespace {
// A vertical inspector must match the viewport width even when a long tensor
// identifier has a larger platform-specific text minimum. Let the layout
// choose the required height, with a real vertical scrollbar for the rest.
class InspectorScrollArea final : public QScrollArea {
public:
    explicit InspectorScrollArea(QWidget*p=nullptr):QScrollArea(p){setWidgetResizable(false);}
    void setInspector(QWidget*content){QScrollArea::setWidget(content);content->installEventFilter(this);fitContent();}
protected:
    bool viewportEvent(QEvent*event)override{bool handled=QScrollArea::viewportEvent(event);
        if(event->type()==QEvent::Resize)fitContent();
        return handled;}
    bool eventFilter(QObject*obj,QEvent*event)override{
        bool handled=QScrollArea::eventFilter(obj,event);
        if(obj==widget()&&event->type()==QEvent::LayoutRequest)fitContent();
        return handled;
    }
private:
    bool fitting_=false;
    void fitContent(){auto*c=widget();if(fitting_||!c||!c->layout()||viewport()->width()<1)return;
        fitting_=true;auto*layout=c->layout();int w=viewport()->width(),h=layout->totalHeightForWidth(w);
        if(h<0)h=layout->totalSizeHint().height();
        h=qMax(qMax(h,layout->totalMinimumSize().height()),viewport()->height());
        if(c->size()!=QSize(w,h))c->resize(w,h);
        fitting_=false;
    }
};
const QColor Ink(tokens::kTextPrimary),Muted(tokens::kTextMuted),Accent(tokens::kAccentCyanBright),Panel(tokens::kSurface),Border(tokens::kBorderSubtle),Bg(tokens::kObsidian);
QColor roleColor(const QString&r){
    static const QMap<QString,QColor> colors{{"Expert","#42d6c4"},{"Shared","#86e7a2"},{"Shared gate","#f1d182"},{"Attention","#7d9cfb"},{"Router","#f2b763"},{"Feedforward","#aa8cf9"},{"Norm","#8899ad"},{"Scale","#e9849e"},{"Embedding","#81c1ec"},{"Output","#c4e47f"},{"Auxiliary","#d1a5ff"},{"Other","#7a91ad"}};
    return colors.value(r,colors["Other"]);
}
QFont uiFont(int size,int weight=QFont::Normal,bool mono=false){QFont f(mono?tokens::kFontMono:tokens::kFontSans);f.setPointSize(size);f.setWeight(weight);if(!mono)f.setLetterSpacing(QFont::AbsoluteSpacing,0.1);return f;}
QLabel* label(const QString&t,const char*name=nullptr){auto*l=new QLabel(t);if(name)l->setObjectName(name);l->setTextFormat(Qt::PlainText);return l;}
QPushButton* button(const QString&t,const char*name=nullptr){auto*b=new QPushButton(t);if(name)b->setObjectName(name);b->setCursor(Qt::PointingHandCursor);return b;}
QFrame* line(){auto*f=new QFrame;f->setObjectName("rule");f->setFixedHeight(1);return f;}
QString trimmed(const QString&s,int n){return s.size()>n?s.left(n-1)+"…":s;}
QColor shade(const QColor&c,float s){return QColor(qBound(0,int(c.red()*s),255),qBound(0,int(c.green()*s),255),qBound(0,int(c.blue()*s),255),c.alpha());}
struct Block {QVector3D pos,size;QColor color;int layer,tensor;QString role,label;U64 bytes;bool selected=false;};
struct Face {QPolygonF poly;float depth;QColor color;int layer,tensor;bool selected;QString label;};
QVector<Block> blocks(const Model&m,ViewMode mode,int sl,int st,const ScopeDeckLayout&plan){
    QVector<Block>out;
    auto scale=[](U64 bytes){return qBound(.42f,float(.42+std::log10(double(bytes)+1)*.23),3.3f);};
    if(mode==ViewMode::Layer){
      int l=sl;if(!m.layers.contains(l))l=m.layers.firstKey();const auto &ids=m.layers[l];int selected=ids.indexOf(st);int start=selected<0?0:(selected/96)*96;int shown=qMin(ids.size()-start,96);
      // Individual blocks denote tensor descriptors; any omitted tail remains in the hierarchy.
      int cols=qCeil(std::sqrt(double(qMax(1,shown))));for(int j=0;j<shown;j++){int i=ids[start+j];const auto&t=m.tensors[i];
        float x=(j%cols-(cols-1)*.5f)*2.25f,z=(j/cols-(qCeil(double(shown)/cols)-1)*.5f)*2.0f;
        float h=scale(t.bytes);float w=1.55f,d=1.3f;
        if(t.shape.size()>=2&&t.shape.last()>0&&t.shape[t.shape.size()-2]>0){double aspect=double(t.shape.last())/double(t.shape[t.shape.size()-2]);w=float(qBound(.8,std::pow(aspect,.18)*1.55,1.98));d=float(qBound(.75,std::pow(aspect,-.18)*1.3,1.74));}
        out<<Block{QVector3D(x,h/2,z),QVector3D(w,h,d),roleColor(t.role),l,i,t.role,t.name,t.bytes,i==st};
      }return out;
    }
    QStringList activeRoles;for(const auto&r:roleOrder())if(m.roleCounts.contains(r))activeRoles<<r;
    for(int j=0;j<plan.groups.size();j++){const auto&g=plan.groups[j];const auto&byRole=g.roleBytes;int k=0;
      for(const auto&role:activeRoles){
        int lane=k++;if(!byRole.contains(role))continue;U64 roleBytes=byRole.value(role);
        float depth=scale(roleBytes)*.77f+1.5f,h=mode==ViewMode::Stack?.25f:.29f;
        const int first=g.keys.first(),last=g.keys.last();const auto pos=plan.location(j,lane);
        out<<Block{pos,QVector3D(mode==ViewMode::Exploded?1.36f:1.1f*.88f,h,depth),roleColor(role),first,-1,role,first==last?m.groupLabel(first):m.groupLabel(first)+" … "+m.groupLabel(last),roleBytes,plan.selected(j,sl)};
      }
    }return out;
}
void capsule(QPainter&p,QPointF pos,const QString&s,QColor fg,QColor bg,int size=9){
    p.setFont(uiFont(size,QFont::DemiBold));QFontMetricsF fm(p.font());QRectF r(pos.x(),pos.y(),fm.horizontalAdvance(s)+20,24);
    p.setPen(QPen(shade(bg,1.35),1));p.setBrush(bg);p.drawRoundedRect(r,7,7);p.setPen(fg);p.drawText(r.adjusted(10,0,-10,0),Qt::AlignVCenter|Qt::AlignLeft,s);
}
}
AtlasViewport::AtlasViewport(QWidget*p):QWidget(p){setObjectName("atlasViewport");setFocusPolicy(Qt::StrongFocus);setMinimumSize(320,280);setMouseTracking(true);setCursor(Qt::OpenHandCursor);setAccessibleName("3D checkpoint atlas");setToolTip("Drag to orbit · Wheel to zoom · Click a block to select · R to fit");}
void AtlasViewport::setModel(const Model*m){model_=m;layer_=-2;tensor_=-1;resetCamera();}
void AtlasViewport::setSelection(int layer,int tensor){layer_=layer;tensor_=tensor;update();}
void AtlasViewport::setMode(ViewMode m){mode_=m;zoom_=1.f;update();}
void AtlasViewport::setSeparation(int value){separation_=qBound(0,value,100);update();}
void AtlasViewport::adoptCamera(AtlasCamera c){if(!std::isfinite(c.yaw)||!std::isfinite(c.pitch)||!std::isfinite(c.zoom))return;yaw_=c.yaw;pitch_=qBound(-1.25f,c.pitch,1.25f);zoom_=qBound(.3f,c.zoom,4.f);update();}
void AtlasViewport::resetCamera(){adoptCamera({});if(onCamera)onCamera(camera());}
void AtlasViewport::paintEvent(QPaintEvent*){
    QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.setRenderHint(QPainter::TextAntialiasing);
    QLinearGradient sky(0,0,width(),height());sky.setColorAt(0,QColor("#0b1423"));sky.setColorAt(.55,QColor("#0b1625"));sky.setColorAt(1,QColor("#101b2a"));p.fillRect(rect(),sky);
    QRadialGradient glow(QPointF(width()*.49,height()*.5),qMax(width(),height())*.7);glow.setColorAt(0,QColor(38,95,112,36));glow.setColorAt(1,QColor(13,21,34,0));p.fillRect(rect(),glow);
    p.setPen(QColor("#1e2e43"));for(int x=24;x<width();x+=34)for(int y=18;y<height();y+=34)p.drawPoint(x,y);
    p.setPen(QPen(QColor("#1d2d41"),1));
    const bool scopedModel=model_&&!model_->scopedLabels.isEmpty()&&mode_!=ViewMode::Layer;
    capsule(p,QPointF(16,16),scopedModel?(mode_==ViewMode::Exploded?"SCOPED DECKS  /  EXPLODED":"SCOPED DECKS  /  STACK"):mode_==ViewMode::Exploded?"EXPLODED  /  ROLE LANES":property("linkedStackLegend").toBool()?"STACK  /  STORED ROLES":"ORTHOGRAPHIC · 3D ATLAS",Accent,QColor("#152e36"));
    p.setFont(uiFont(9));p.setPen(Muted);const auto sub=scopedModel?(model_->layers.contains(layer_)?QString("Selected %1 · stored scope families, no links").arg(model_->groupLabel(layer_)):QString("Distinct stored scope families · no inferred connections")):mode_==ViewMode::Exploded?QString("Layer rows · stable role columns · no inferred connections"):QString("Tensor-storage topology · no inferred neural activations");p.drawText(QRect(16,45,width()-32,24),Qt::AlignLeft|Qt::AlignVCenter,QFontMetrics(p.font()).elidedText(sub,Qt::ElideRight,width()-32));
    hits_.clear();annotationOcclusion_.clear();paintHitClip_={};dataBounds_={};visibleBoxes_=0;visibleTensorIds_.clear();
    if(!model_||model_->tensors.isEmpty()){
      // Deliberately abstract empty state, not a fabricated model.
      QPointF c(width()*.5,height()*.48);p.setPen(QPen(QColor("#395269"),1.2,Qt::DashLine));p.setBrush(Qt::NoBrush);
      for(int i=0;i<3;i++){float y=-18+i*25;QPolygonF q;q<<c+QPointF(0,-54+y)<<c+QPointF(73,-14+y)<<c+QPointF(0,26+y)<<c+QPointF(-73,-14+y);p.drawPolygon(q);}
      p.setPen(Ink);p.setFont(uiFont(19,QFont::DemiBold));p.drawText(QRectF(16,c.y()+108,width()-32,40),Qt::AlignHCenter,"Your model, made visible.");
      p.setPen(Muted);p.setFont(uiFont(10));p.drawText(QRectF(24,c.y()+152,width()-48,46),Qt::AlignHCenter|Qt::TextWordWrap,"Open local SafeTensors, a shard index, GGUF or a supported MOEX archive. The atlas starts empty.");
      p.setPen(QColor("#60809c"));p.setFont(uiFont(9));p.drawText(QRect(16,height()-58,width()-32,18),Qt::AlignCenter,"LOCAL STORAGE VIEW  •  NO INFERENCE IN THIS ATLAS");return;
    }
    p.setFont(uiFont(8));QFontMetrics roleFm(p.font());QVector<QPair<QString,QPoint>> legend;int lx=16,row=0;for(const auto&r:roleOrder()){if(!model_->roleCounts.contains(r))continue;int w=roleFm.horizontalAdvance(r)+26;if(lx+w>width()-12&&lx>16){row++;lx=16;}legend.append({r,QPoint(lx,row)});lx+=w;}
    int legendTop=height()-27-(row+1)*17,captionTop=legendTop-24;
    p.drawLine(0,legendTop-6,width(),legendTop-6);
    const float visualAspect=float(qMax(1,width()-90))/qMax(1,captionTop-100);
    const ScopeDeckLayout plan(*model_,mode_==ViewMode::Exploded,separation_,visualAspect,mode_!=ViewMode::Layer);const int nGroups=plan.groups.size();
    const auto bs=blocks(*model_,mode_,layer_,tensor_,plan);visibleBoxes_=bs.size();for(const auto&b:bs)if(b.tensor>=0)visibleTensorIds_.insert(b.tensor);
    float cy=std::cos(yaw_),sy=std::sin(yaw_),cp=std::cos(pitch_),sp=std::sin(pitch_);
    auto rotate=[&](QVector3D v){float x=cy*v.x()+sy*v.z(), z=-sy*v.x()+cy*v.z();return QVector3D(x,cp*v.y()-sp*z,sp*v.y()+cp*z);};
    std::array<QVector3D,8>corner{{{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}}};
    constexpr int fidx[6][4]={{0,1,2,3},{4,7,6,5},{0,4,5,1},{3,2,6,7},{0,3,7,4},{1,5,6,2}};
    constexpr float shadeFactors[6]={.54f,.9f,.5f,1.33f,.72f,1.07f};
    QRectF range;bool first=true;
    auto local=[&](const Block&b,QVector3D a){return rotate(b.pos+QVector3D(a.x()*b.size.x()*.5f,a.y()*b.size.y()*.5f,a.z()*b.size.z()*.5f));};
    for(const auto&b:bs)for(auto v:corner){auto x=local(b,v);QPointF q(x.x(),-x.y());if(first){range=QRectF(q,QSizeF(.001,.001));first=false;}else range=range.united(QRectF(q,QSizeF(.001,.001)));}
    const int side=mode_==ViewMode::Exploded?18:49;const QRectF stage(side,88,qMax(1,width()-side*2),qMax(1,captionTop-100));float scale=qMin(float(stage.width()/qMax(.01,range.width())),float(stage.height()/qMax(.01,range.height())))*zoom_*.87f;
    QPointF center=stage.center()-range.center()*scale;
    auto project=[&](QVector3D v){return center+QPointF(v.x()*scale,-v.y()*scale);};
    // floor reference grid is only an orientation aid.
    p.save();p.setClipRect(QRect(0,76,width(),qMax(1,captionTop-76)));p.setPen(QPen(QColor(54,85,109,plan.separated()&&mode_!=ViewMode::Layer?42:65),1));float minY=mode_==ViewMode::Layer?-.18f:plan.floorY();
    const int extent=mode_!=ViewMode::Layer&&plan.separated()?qCeil(plan.halfExtent()):8;const int gridStep=qMax(1,extent/12);for(int i=-8;i<=8;i++)p.drawLine(project(rotate(QVector3D(-extent,minY,i))),project(rotate(QVector3D(extent,minY,i))));for(int i=-extent;i<=extent;i+=gridStep)p.drawLine(project(rotate(QVector3D(i,minY,-8))),project(rotate(QVector3D(i,minY,8))));
    if(mode_==ViewMode::Stack&&plan.separated()){for(const auto&d:plan.decks){const float x0=d.origin-d.width*.5f,x1=d.origin+d.width*.5f,y=plan.location(d.rows.first(),0).y()-.24f;QPolygonF base;for(auto v:{QVector3D(x0,y,-1.9f),QVector3D(x1,y,-1.9f),QVector3D(x1,y,1.9f),QVector3D(x0,y,1.9f)})base<<project(rotate(v));p.setPen(QPen(QColor(80,178,190,110),1));p.setBrush(QColor(41,109,123,32));p.drawPolygon(base);}}
    p.restore();
    if(mode_==ViewMode::Exploded){
        p.save();p.setClipRect(QRect(0,76,width(),qMax(1,captionTop-76)));
        // Faint row shelves are paint guides. Only true tensor roles become
        // pickable blocks; absent roles remain empty.
        for(int j=0;j<nGroups;++j){
            bool selected=plan.selected(j,layer_);
            auto left=plan.location(j,0),right=plan.location(j,plan.lanes()-1);
            const float y=left.y()-.23f;const float x1=left.x()-.85f,x2=right.x()+.85f;
            QPolygonF plate;for(auto v:{QVector3D(x1,y,-1.65f),QVector3D(x2,y,-1.65f),QVector3D(x2,y,1.65f),QVector3D(x1,y,1.65f)})plate<<project(rotate(v));
            p.setPen(QPen(selected?QColor(89,242,209,165):QColor(97,145,170,56),selected?1.5:.65));
            p.setBrush(selected?QColor(43,197,173,44):QColor(72,107,129,17));p.drawPolygon(plate);
        }
        p.restore();
    }
    QVector<Face>faces;faces.reserve(bs.size()*3);
    for(const auto&b:bs){
      std::array<QVector3D,8>v;for(int i=0;i<8;i++)v[i]=local(b,corner[i]);
      for(int k=0;k<6;k++){
        auto a=v[fidx[k][0]],h=v[fidx[k][1]],c=v[fidx[k][2]];
        QVector3D n=QVector3D::crossProduct(h-a,c-a);
        // Faces are clockwise in view-space for the near side.
        if(n.z()>=0)continue;
        QPolygonF poly;float d=0;for(int j=0;j<4;j++){auto x=v[fidx[k][j]];poly<<project(x);d+=x.z();}
        QColor base=shade(b.color,shadeFactors[k]*.84f);if(mode_!=ViewMode::Layer&&b.selected)base=base.lighter(116);
        faces<<Face{poly,d*.25f,base,b.layer,b.tensor,b.selected,b.label+" · "+b.role+" · "+humanBytes(b.bytes)};
      }
    }
    std::sort(faces.begin(),faces.end(),[](const Face&a,const Face&b){return a.depth<b.depth;});
    paintHitClip_=QRect(0,76,width(),qMax(1,captionTop-76));
    p.save();p.setClipRect(paintHitClip_);QHash<int,int> deckByKey;QMap<int,QRectF> deckBounds;if(mode_!=ViewMode::Layer&&plan.separated())for(const auto&g:plan.groups)deckByKey.insert(g.keys.first(),g.deck);
    for(const auto&f:faces){
      if(f.selected){p.setPen(QPen(QColor("#d6fff6"),1.35));}else p.setPen(QPen(shade(f.color,.53),.7));
      QRectF bounds=f.poly.boundingRect();if(deckByKey.contains(f.layer)){auto&box=deckBounds[deckByKey.value(f.layer)];box=box.isNull()?bounds:box.united(bounds);}dataBounds_=dataBounds_.isNull()?bounds:dataBounds_.united(bounds);QLinearGradient surface(bounds.topLeft(),bounds.bottomRight());surface.setColorAt(0,f.color.lighter(112));surface.setColorAt(1,shade(f.color,.77f));p.setBrush(surface);p.drawPolygon(f.poly);hits_<<Hit{f.poly,f.layer,f.tensor,f.label};
    }
    // Sparse leader labels communicate actual identity, never invented connectivity.
    QMap<int,const Block*> labelBlocks;for(const auto&b:bs){if(mode_==ViewMode::Layer){if(b.selected)labelBlocks[b.tensor]=&b;}else if(!labelBlocks.contains(b.layer)||b.pos.x()>labelBlocks[b.layer]->pos.x())labelBlocks[b.layer]=&b;}
    QVector<const Block*> labeled;auto chosen=labelBlocks.values();if(mode_==ViewMode::Layer){for(auto b:chosen)labeled<<b;}else if(!plan.separated()){if(mode_==ViewMode::Exploded){for(const auto* b:chosen)if(b->selected)labeled<<b;}int stride=qMax(1,qCeil(double(chosen.size())/6.0));for(int k=0;k<chosen.size();k++)if(k==0||k==chosen.size()-1||k%stride==0||chosen[k]->selected)labeled<<chosen[k];}
    p.setFont(uiFont(8,QFont::DemiBold));QVector<QRectF> usedLabels;
    for(const auto*b:labeled){auto anchor=project(rotate(b->pos+QVector3D(b->size.x()*.5f,b->size.y()*.5f,0)));
      QString txt=mode_==ViewMode::Layer?trimmed(b->label.section('.',-2),22):b->label;
      auto fm=QFontMetricsF(p.font());float tw=float(fm.horizontalAdvance(txt)+14);QRectF lr(qBound(12.0,anchor.x()+18,double(width())-tw-12),qBound(83.0,anchor.y()-12,double(captionTop)-25),tw,21);
      bool overlaps=false;for(auto r:usedLabels)if(r.adjusted(-3,-3,3,3).intersects(lr)){overlaps=true;break;}if(overlaps)continue;usedLabels<<lr;annotationOcclusion_<<lr;
      p.setPen(QPen(b->selected?Accent:QColor("#4b728c"),1));p.drawLine(anchor,lr.center());p.setBrush(QColor("#15283b"));p.drawRoundedRect(lr,5,5);p.setPen(b->selected?QColor("#b8fff3"):QColor("#9bb8d0"));p.drawText(lr.adjusted(7,0,-7,0),Qt::AlignVCenter|Qt::AlignLeft,txt);}
    if(mode_!=ViewMode::Layer&&plan.separated()){
      // Non-pickable scope titles are anchored to actual deck bounds; no neural edges.
      p.setFont(uiFont(8,QFont::DemiBold));QVector<QRectF> deckLabels;
      for(int di=0;di<plan.decks.size();++di){const auto&d=plan.decks[di];const auto bounds=deckBounds.value(di);if(bounds.isNull()||!bounds.intersects(paintHitClip_))continue;QString title=QString("%1 · %2").arg(width()<600?d.compact:d.title).arg(d.keys.size());float w=QFontMetricsF(p.font()).horizontalAdvance(title)+14;QRectF r(qBound(8.,bounds.center().x()-w*.5,double(width())-w-8.),qBound(78.,bounds.top()-23.,double(captionTop)-21.),w,20);if(r.intersects(bounds)){// At deep zoom the actual deck can extend past the paint clip; the caption still names all families.
          if(bounds.bottom()+24.<captionTop)r.moveTop(bounds.bottom()+3.);else continue;}bool overlap=false;for(auto previous:deckLabels)if(previous.intersects(r))overlap=true;for(auto previous:usedLabels)if(previous.intersects(r))overlap=true;if(overlap){QRectF alt=r;alt.moveTop(qBound(78.,r.top()-23.,double(captionTop)-21.));overlap=false;for(auto previous:deckLabels)if(previous.intersects(alt))overlap=true;for(auto previous:usedLabels)if(previous.intersects(alt))overlap=true;if(!overlap)r=alt;}if(overlap)continue;deckLabels<<r;annotationOcclusion_<<r;p.setBrush(QColor("#152d3b"));p.setPen(QPen(QColor("#3b687c"),1));p.drawRoundedRect(r,5,5);p.setPen(QColor("#b8e3ed"));p.drawText(r,Qt::AlignCenter,title);}
    }
    p.restore();
    p.setPen(Muted);p.setFont(uiFont(9));QString desc=mode_==ViewMode::Layer?QString("%1 · %2 tensor blocks shown").arg(model_->groupLabel(layer_)).arg(bs.size()):QString("%1 · %2 role blocks · %3 layer groups").arg(mode_==ViewMode::Stack?"Stack":"Exploded").arg(bs.size()).arg(model_->layers.size());
    if(mode_==ViewMode::Layer&&model_->layers.contains(layer_)){const auto&ids=model_->layers[layer_];int at=ids.indexOf(tensor_);int start=at<0?0:(at/96)*96;if(ids.size()>96)desc=QString("%1 · tensors %2–%3 of %4").arg(model_->groupLabel(layer_)).arg(start+1).arg(qMin(start+96,ids.size())).arg(ids.size());}
    if(mode_!=ViewMode::Layer&&model_->layers.size()>128)desc=QString("%1 · %2 role blocks · %3 consecutive layer groups from %4").arg(mode_==ViewMode::Stack?"Stack":"Exploded").arg(bs.size()).arg(qCeil(double(model_->layers.size())/qCeil(double(model_->layers.size())/128))).arg(model_->layers.size());
    if(mode_==ViewMode::Exploded)desc=QString("%1 banks  ·  %2 role lanes  ·  %3 stored groups  ·  %4 role blocks").arg(plan.bankCount()).arg(plan.lanes()).arg(nGroups).arg(bs.size());
    if(mode_!=ViewMode::Layer&&plan.separated()){QStringList summaries;for(const auto&deck:plan.decks)summaries<<QString("%1 %2").arg(deck.title).arg(deck.keys.size());desc=summaries.join("  ·  ")+QString("  ·  %1 role blocks").arg(bs.size());}
    const auto spoken=desc+(model_->layers.contains(layer_)?" · selected "+model_->groupLabel(layer_):QString{})+" · stored tensor roles and ranges only, no inferred graph.";if(accessibleDescription()!=spoken)setAccessibleDescription(spoken);QFontMetrics captionFm(p.font());p.drawText(QRect(16,captionTop,width()-32,18),Qt::AlignLeft|Qt::AlignVCenter,captionFm.elidedText(desc,Qt::ElideRight,width()-32));
    p.setFont(uiFont(8));for(const auto&entry:legend){int x=entry.second.x(),y=legendTop+entry.second.y()*17;p.setPen(Qt::NoPen);p.setBrush(roleColor(entry.first));p.drawRoundedRect(x,y+3,8,8,2,2);p.setPen(Muted);p.drawText(x+13,y+12,entry.first);}
    p.setPen(QColor("#58748e"));p.setFont(uiFont(8));p.drawText(QRect(16,height()-26,width()-32,17),Qt::AlignLeft,"DRAG ORBIT · SCROLL ZOOM · CLICK SELECT · R RESET");
    p.drawText(QRect(16,height()-26,width()-32,17),Qt::AlignRight,QString::number(int(zoom_*100))+"%");
}
const AtlasViewport::Hit* AtlasViewport::hitAt(QPoint pos)const {
    if(!paintHitClip_.contains(pos)){return nullptr;}for(auto r:annotationOcclusion_)if(r.contains(pos))return nullptr;
    for(auto it=hits_.crbegin();it!=hits_.crend();++it)if(it->polygon.containsPoint(pos,Qt::OddEvenFill))return &*it;
    return nullptr;
}
void AtlasViewport::mousePressEvent(QMouseEvent*e){if(e->button()==Qt::LeftButton){dragging_=true;last_=press_=e->pos();setCursor(Qt::ClosedHandCursor);setFocus();}}
void AtlasViewport::mouseMoveEvent(QMouseEvent*e){if(dragging_){auto d=e->pos()-last_;last_=e->pos();yaw_+=d.x()*.007f;pitch_=qBound(-1.25f,pitch_+d.y()*.005f,1.25f);update();if(onCamera)onCamera(camera());}else{const auto*hit=hitAt(e->pos());QString tip=hit?hit->label:QString();setCursor(tip.isEmpty()?Qt::OpenHandCursor:Qt::PointingHandCursor);if(!tip.isEmpty())QToolTip::showText(e->globalPos(),tip,this);else QToolTip::hideText();}}
void AtlasViewport::mouseReleaseEvent(QMouseEvent*e){if(dragging_&&e->button()==Qt::LeftButton){dragging_=false;setCursor(Qt::OpenHandCursor);if((e->pos()-press_).manhattanLength()<6&&onPick){if(const auto*hit=hitAt(e->pos()))onPick(hit->layer,hit->tensor);}}}
void AtlasViewport::wheelEvent(QWheelEvent*e){zoom_=qBound(.3f,zoom_*std::pow(1.12f,e->angleDelta().y()/120.f),4.0f);update();if(onCamera)onCamera(camera());e->accept();}
void AtlasViewport::keyPressEvent(QKeyEvent*e){
    switch(e->key()){case Qt::Key_R:resetCamera();return;case Qt::Key_Left:yaw_-=.12f;break;case Qt::Key_Right:yaw_+=.12f;break;
    case Qt::Key_Up:pitch_=qBound(-1.25f,pitch_-.12f,1.25f);break;case Qt::Key_Down:pitch_=qBound(-1.25f,pitch_+.12f,1.25f);break;
    default:QWidget::keyPressEvent(e);return;}update();if(onCamera)onCamera(camera());e->accept();
}
Heatmap::Heatmap(QWidget*p):QWidget(p){setMinimumHeight(136);setMaximumHeight(194);setAccessibleName("Bounded tensor sample heatmap");}
void Heatmap::setSample(const Sample&s){sample_=s;update();}
void Heatmap::clear(){sample_={};update();}
void Heatmap::paintEvent(QPaintEvent*){QPainter p(this);p.setRenderHint(QPainter::Antialiasing);p.setBrush(QColor("#0d1521"));p.setPen(QPen(Border));p.drawRoundedRect(rect().adjusted(0,0,-1,-1),8,8);if(sample_.values.isEmpty()){p.setFont(uiFont(9));p.setPen(Muted);p.drawText(rect().adjusted(12,0,-12,0),Qt::AlignCenter|Qt::TextWordWrap,"Select a tensor to inspect exact local bytes.");return;}
    double maxAbs=0;for(double x:sample_.values)if(std::isfinite(x))maxAbs=qMax(maxAbs,std::abs(x));if(maxAbs==0)maxAbs=1;
    const int cols=24,rows=qCeil(double(sample_.values.size())/cols);float sx=float(width()-22)/cols,sy=float(height()-34)/qMax(1,rows);for(int i=0;i<sample_.values.size();i++){double v=sample_.values[i];float t=std::isfinite(v)?float(qBound(0.,std::abs(v)/maxAbs,1.)):1;QColor c=std::isfinite(v)?(v<0?QColor("#8b8cf7"):QColor("#47dec7")):QColor("#f17b93");if(!sample_.rawBytes)c=shade(c,.15f+.85f*std::sqrt(t));else c=shade(QColor("#60b0de"),.12f+.88f*t);p.fillRect(QRectF(11+i%cols*sx,9+i/cols*sy,qMax(1.f,sx-.7f),qMax(1.f,sy-.7f)),c);}
    p.setFont(uiFont(8));p.setPen(Muted);p.drawText(QRect(11,height()-22,width()-22,18),Qt::AlignLeft|Qt::AlignVCenter,sample_.rawBytes?"RAW BYTE INTENSITY":"SIGNED VALUES · PREFIX SAMPLE");}
void installTheme(QApplication&a){
    a.setStyle("Fusion");a.setFont(uiFont(10));QPalette pal;pal.setColor(QPalette::Window,Bg);pal.setColor(QPalette::WindowText,Ink);pal.setColor(QPalette::Base,QColor(tokens::kSurfaceDeep));pal.setColor(QPalette::AlternateBase,QColor(tokens::kSurfaceElevated));pal.setColor(QPalette::Text,Ink);pal.setColor(QPalette::Button,Panel);pal.setColor(QPalette::ButtonText,Ink);pal.setColor(QPalette::Highlight,QColor(tokens::kSurfaceCyan));pal.setColor(QPalette::HighlightedText,QColor(tokens::kTextBright));pal.setColor(QPalette::ToolTipBase,QColor(tokens::kSurfaceElevated));pal.setColor(QPalette::ToolTipText,Ink);a.setPalette(pal);
    QString css=QStringLiteral(R"CSS(
    QWidget { color:{{textPrimary}}; background:{{obsidian}}; }
    QLabel { background:transparent; }
    QFrame#topbar { background:{{surface}}; border-bottom:1px solid {{borderSubtle}}; }
    QFrame#toolbar { background:{{surfaceDeep}}; border:1px solid {{borderSubtle}}; border-radius:10px; }
    QFrame#panel { background:{{surface}}; border:1px solid {{borderSubtle}}; border-radius:10px; }
    QFrame#panel QWidget { background:transparent; }
    QFrame#rule { background:{{hairline}}; }
    QLabel#eyebrow { color:{{accentCyanBright}}; font-size:10px; font-weight:700; letter-spacing:2px; }
    QLabel#muted { color:{{textMuted}}; font-size:11px; }
    QLabel#small { color:{{textMuted}}; font-size:10px; }
    QLabel#section { font-size:14px; font-weight:700; color:{{textPrimary}}; }
    QLabel#hero { font-size:22px; font-weight:700; color:{{textBright}}; }
    QLabel#badge { padding:6px 8px; color:{{accentCyanBright}}; background:{{surfaceCyan}}; border:1px solid {{accentCyan}}; border-radius:6px; font-size:10px; font-weight:700; }
    QLabel#neutralBadge { padding:5px 8px; color:{{textOnTint}}; background:{{surfaceElevated}}; border:1px solid {{borderStrong}}; border-radius:6px; font-size:10px; }
    QLabel#footer { color:{{textMuted}}; font-size:11px; padding:8px 10px; background:{{surface}}; border-top:1px solid {{borderSubtle}}; }
    QPushButton { background:{{surfaceElevated}}; color:{{textPrimary}}; padding:8px 12px; border:1px solid {{controlBorder}}; border-radius:7px; font-weight:600; }
    QPushButton:hover { background:{{surfaceHover}}; border-color:{{controlBorderHover}}; }
    QPushButton:pressed { background:{{surfaceCyan}}; color:{{accentCyanBright}}; }
    QPushButton:focus { border:2px solid {{focusRing}}; }
    QPushButton:disabled { color:{{textMuted}}; background:{{surfaceDeep}}; border-color:{{borderSubtle}}; }
    QPushButton#primary { background:{{accentCyan}}; color:{{textInverse}}; border-color:{{accentCyan}}; font-weight:800; }
    QPushButton#primary:hover { background:{{accentCyanBright}}; }
    QPushButton#mode { padding:7px 9px; color:{{textMuted}}; font-size:11px; }
    QPushButton#mode:checked { background:{{surfaceCyan}}; border:1px solid {{accentCyan}}; color:{{accentCyanSoft}}; }
    QLineEdit { color:{{textPrimary}}; background:{{surfaceDeep}}; border:1px solid {{controlBorder}}; border-radius:7px; padding:8px; selection-background-color:{{surfaceCyan}}; }
    QLineEdit:focus { border-color:{{focusRing}}; }
    QTreeWidget,QListWidget,QTableWidget { background:{{surfaceDeep}}; border:1px solid {{borderSubtle}}; border-radius:7px; alternate-background-color:{{surfaceElevated}}; }
    QTreeWidget::item { height:25px; padding:2px; }
    QTreeWidget::item:selected, QListWidget::item:selected { color:{{textBright}}; background:{{surfaceCyan}}; }
    QTreeWidget::item:hover { background:{{surfaceHover}}; }
    QHeaderView::section { background:{{surfaceElevated}}; color:{{textMuted}}; border:0; border-bottom:1px solid {{borderSubtle}}; padding:5px; }
    QTableWidget::item { padding:4px; }
    QSplitter::handle { background:{{obsidian}}; width:7px; }
    QScrollBar:vertical { background:{{obsidian}}; width:10px; border:0; margin:0; }
    QScrollBar::handle:vertical { background:{{controlBorder}}; min-height:25px; border-radius:4px; }
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
    QScrollBar:horizontal { background:{{obsidian}}; height:9px; }
    QScrollBar::handle:horizontal { background:{{controlBorder}}; min-width:25px; border-radius:4px; }
    QToolTip { color:{{textPrimary}}; border:1px solid {{controlBorder}}; background:{{surfaceElevated}}; padding:5px; }
    )CSS");
    css.replace(QStringLiteral("{{obsidian}}"),QString::fromLatin1(tokens::kObsidian))
       .replace(QStringLiteral("{{surfaceDeep}}"),QString::fromLatin1(tokens::kSurfaceDeep))
       .replace(QStringLiteral("{{surface}}"),QString::fromLatin1(tokens::kSurface))
       .replace(QStringLiteral("{{surfaceElevated}}"),QString::fromLatin1(tokens::kSurfaceElevated))
       .replace(QStringLiteral("{{surfaceHover}}"),QString::fromLatin1(tokens::kSurfaceHover))
       .replace(QStringLiteral("{{surfaceCyan}}"),QString::fromLatin1(tokens::kSurfaceCyan))
       .replace(QStringLiteral("{{hairline}}"),QString::fromLatin1(tokens::kHairline))
       .replace(QStringLiteral("{{borderSubtle}}"),QString::fromLatin1(tokens::kBorderSubtle))
       .replace(QStringLiteral("{{borderStrong}}"),QString::fromLatin1(tokens::kBorderStrong))
       .replace(QStringLiteral("{{controlBorder}}"),QString::fromLatin1(tokens::kControlBorder))
       .replace(QStringLiteral("{{controlBorderHover}}"),QString::fromLatin1(tokens::kControlBorderHover))
       .replace(QStringLiteral("{{textBright}}"),QString::fromLatin1(tokens::kTextBright))
       .replace(QStringLiteral("{{textPrimary}}"),QString::fromLatin1(tokens::kTextPrimary))
       .replace(QStringLiteral("{{textOnTint}}"),QString::fromLatin1(tokens::kTextOnTint))
       .replace(QStringLiteral("{{textMuted}}"),QString::fromLatin1(tokens::kTextMuted))
       .replace(QStringLiteral("{{textInverse}}"),QString::fromLatin1(tokens::kTextInverse))
       .replace(QStringLiteral("{{focusRing}}"),QString::fromLatin1(tokens::kFocusRing))
       .replace(QStringLiteral("{{accentCyan}}"),QString::fromLatin1(tokens::kAccentCyan))
       .replace(QStringLiteral("{{accentCyanBright}}"),QString::fromLatin1(tokens::kAccentCyanBright))
       .replace(QStringLiteral("{{accentCyanSoft}}"),QString::fromLatin1(tokens::kAccentCyanSoft));
    a.setStyleSheet(css);
}
#include "inspection/binary-stack.inc"
MainWindow::MainWindow(QWidget*p):QMainWindow(p){setWindowTitle("WeightLab Studio · Native checkpoint atlas");setMinimumSize(760,460);build();auto*screen=QGuiApplication::primaryScreen();const QSize work=screen?screen->availableGeometry().size():QSize(1464,966);resize(qMin(1440,qMax(760,work.width()-24)),qMin(910,qMax(460,work.height()-54)));setShortScreen(height()<680);setNarrowLayout(width()<970);updateStatus();renderDetails();}
void showWorkflowGuide(QWidget*parent);
#include "views/app/welcome-view.inc"
void MainWindow::build(){
    auto*root=new QWidget;auto*all=new QVBoxLayout(root);all->setSizeConstraint(QLayout::SetNoConstraint);all->setContentsMargins(0,0,0,0);all->setSpacing(0);setCentralWidget(root);
    auto*header=new QFrame;topChrome_=header;header->setObjectName("topbar");auto*hh=new QHBoxLayout(header);headerLayout_=hh;hh->setContentsMargins(20,12,20,12);hh->setSpacing(14);
    auto*logo=label("◈");logo->setFont(uiFont(32,QFont::Bold));logo->setStyleSheet("color:#52e6cc");hh->addWidget(logo);secondaryLabels_<<logo;
    auto*brand=new QVBoxLayout;brand->setSpacing(1);brandName_=label("WEIGHTLAB  /  STUDIO");brandName_->setFont(uiFont(13,QFont::Bold));brand->addWidget(brandName_);auto*tagline=label("NATIVE CHECKPOINT WORKBENCH","eyebrow");brand->addWidget(tagline);secondaryLabels_<<tagline;hh->addLayout(brand);hh->addSpacing(18);
    auto*vertical=new QFrame;vertical->setFixedWidth(1);vertical->setStyleSheet("background:#32445a");hh->addWidget(vertical);
    auto*project=new QVBoxLayout;project->setSpacing(2);modelName_=label("No model loaded");modelName_->setFont(uiFont(12,QFont::DemiBold));subtitle_=label("Select a local checkpoint or expert archive","muted");modelName_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);subtitle_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);secondaryLabels_<<subtitle_;project->addWidget(modelName_);project->addWidget(subtitle_);hh->addLayout(project,1);
    sourceBadge_=label("LOCAL · READ ONLY","badge");hh->addWidget(sourceBadge_);
    auto*actions=button("Actions…");actions->setAccessibleName("Open Studio actions");actions->setToolTip("Search local file, expert, router and view actions (Ctrl+K)");actions->setShortcut(QKeySequence("Ctrl+K"));connect(actions,&QPushButton::clicked,this,[this]{chooseAction();});hh->addWidget(actions);
    auto*open=button("Open file…","primary");open->setShortcut(QKeySequence::Open);open->setToolTip("Open local SafeTensors, a shard index (with or without weights), GGUF, MOEX v2/v3, pinned Kimi v4, declared v5 or two-slot v6 (Ctrl+O)");open->setObjectName("primary");connect(open,&QPushButton::clicked,this,[this]{chooseFile();});hh->addWidget(open);all->addWidget(header);
    auto*body=new QWidget;auto*bl=new QVBoxLayout(body);bodyLayout_=bl;bl->setContentsMargins(14,12,14,10);bl->setSpacing(10);
    auto*command=new QFrame;commandChrome_=command;command->setObjectName("toolbar");auto*cmd=new QHBoxLayout(command);controlsLayout_=cmd;cmd->setContentsMargins(13,8,13,8);cmd->setSpacing(12);
    regularHero_=new QWidget;auto*hero=new QVBoxLayout(regularHero_);hero->setContentsMargins(0,0,0,0);hero->setSpacing(0);auto*atlasKicker=label("MODEL ATLAS","eyebrow");hero->addWidget(atlasKicker);secondaryLabels_<<atlasKicker;workspaceHeading_=label("Choose a source","hero");hero->addWidget(workspaceHeading_);cmd->addWidget(regularHero_);
    paneSwitch_=new QWidget;paneSwitch_->setAccessibleName("Workspace side panel");auto*switchRow=new QHBoxLayout(paneSwitch_);switchRow->setContentsMargins(0,0,0,0);switchRow->setSpacing(4);auto*grp=new QButtonGroup(paneSwitch_);chooseExplore_=button("Explore","mode");chooseInspect_=button("Inspect","mode");chooseExplore_->setAccessibleName("Show model explorer panel");chooseInspect_->setAccessibleName("Show selected tensor inspector panel");chooseExplore_->setToolTip("Explore stored model hierarchy (Alt+E)");chooseInspect_->setToolTip("Inspect current tensor and file operations (Alt+I)");for(auto*b:{chooseExplore_,chooseInspect_}){b->setCheckable(true);grp->addButton(b);switchRow->addWidget(b);}chooseExplore_->setShortcut(QKeySequence("Alt+E"));chooseInspect_->setShortcut(QKeySequence("Alt+I"));connect(chooseExplore_,&QPushButton::clicked,this,[this]{showNarrowSide(false);});connect(chooseInspect_,&QPushButton::clicked,this,[this]{showNarrowSide(true);});chooseExplore_->setChecked(true);paneSwitch_->hide();cmd->addWidget(paneSwitch_);cmd->addStretch();
    scopeButton_=button("File scope","mode");scopeButton_->setAccessibleName("Current file scope and available actions");scopeButton_->setToolTip("See what this file can actually do (Alt+F)");scopeButton_->setFocusPolicy(Qt::StrongFocus);scopeButton_->setSizePolicy(QSizePolicy::Minimum,QSizePolicy::Fixed);scopeButton_->setShortcut(QKeySequence("Alt+F"));connect(scopeButton_,&QPushButton::clicked,this,[this]{chooseWorkspaceScope();});cmd->addWidget(scopeButton_);
    bindButton_=button("Load binding…");bindButton_->setToolTip("Load the original WeightLab binding v2 to authorize exact expert export");connect(bindButton_,&QPushButton::clicked,this,[this]{chooseBinding();});cmd->addWidget(bindButton_);bindButton_->hide();
    exportButton_=button("Export expert .moex");exportButton_->setToolTip("Export one hash-bound expert to WeightLab MOEX v2");exportButton_->setEnabled(false);connect(exportButton_,&QPushButton::clicked,this,[this]{chooseExport();});cmd->addWidget(exportButton_);exportButton_->hide();bl->addWidget(command);
    auto*split=new QSplitter(Qt::Horizontal);split->setChildrenCollapsible(false);workspacePages_=new QStackedWidget;workspacePages_->addWidget(makeWelcome());workspacePages_->addWidget(split);workspacePages_->setCurrentIndex(0);bl->addWidget(workspacePages_,1);
    auto*left=new QFrame;explorerPanel_=left;left->setObjectName("panel");left->setMinimumWidth(220);left->setMaximumWidth(400);auto*ll=new QVBoxLayout(left);ll->setContentsMargins(12,12,12,12);ll->setSpacing(9);
    ll->addWidget(label("01 / EXPLORE","eyebrow"));ll->addWidget(label("Model hierarchy","section"));
    search_=new QLineEdit;search_->setPlaceholderText("Search tensors, layer, dtype…");search_->setClearButtonEnabled(true);search_->setAccessibleName("Search checkpoint tensors");connect(search_,&QLineEdit::textChanged,this,[this]{treeRebuild();});ll->addWidget(search_);
    treeCount_=label("No tensors loaded","muted");ll->addWidget(treeCount_);
    tree_=new QTreeWidget;tree_->setHeaderHidden(true);tree_->setUniformRowHeights(true);tree_->setAllColumnsShowFocus(true);tree_->setAccessibleName("Checkpoint hierarchy");tree_->setIndentation(15);tree_->setHorizontalScrollMode(QAbstractItemView::ScrollPerPixel);tree_->header()->setSectionResizeMode(0,QHeaderView::ResizeToContents);tree_->setContextMenuPolicy(Qt::CustomContextMenu);connect(tree_,&QTreeWidget::customContextMenuRequested,this,[this](QPoint p){auto*i=tree_->itemAt(p);if(!i||!model_)return;int ti=i->data(0,Qt::UserRole).toInt();if(ti<0)return;QMenu menu(this);auto*c=menu.addAction("Copy full tensor name");if(menu.exec(tree_->viewport()->mapToGlobal(p))==c)QApplication::clipboard()->setText(model_->tensors[ti].name);});
    connect(tree_,&QTreeWidget::currentItemChanged,this,[this](QTreeWidgetItem*i,QTreeWidgetItem*){if(!i||rebuilding_)return;int ti=i->data(0,Qt::UserRole).toInt();int li=i->data(0,Qt::UserRole+1).toInt();if(ti>=0)selectTensor(ti);else selectLayer(li);});
    connect(tree_,&QTreeWidget::itemExpanded,this,[this](QTreeWidgetItem*p){if(p&&!p->parent()){int l=p->data(0,Qt::UserRole+1).toInt();populateHierarchy(l,hierarchyPages_.value(l,0));}});
    connect(tree_,&QTreeWidget::itemCollapsed,this,[this](QTreeWidgetItem*p){if(!p||p->parent()||rebuilding_)return;QScopedValueRollback<bool> guard(rebuilding_,true);qDeleteAll(p->takeChildren());});
    ll->addWidget(tree_,1);
    hierarchyControls_=new QWidget;auto*hp=new QHBoxLayout(hierarchyControls_);hp->setContentsMargins(0,0,0,0);hp->setSpacing(4);
    hierarchyPrev_=button("‹","hierPrev");hierarchyNext_=button("›","hierNext");hierarchyRange_=label("","muted");hierarchyRange_->setAlignment(Qt::AlignCenter);
    hierarchyPrev_->setAccessibleName("Previous hierarchy page");hierarchyNext_->setAccessibleName("Next hierarchy page");
    hierarchyPrev_->setToolTip("Previous page of matching tensors in the selected layer");hierarchyNext_->setToolTip("Next page of matching tensors in the selected layer");
    hp->addWidget(hierarchyPrev_);hp->addWidget(hierarchyRange_,1);hp->addWidget(hierarchyNext_);hierarchyControls_->hide();ll->addWidget(hierarchyControls_);
    connect(hierarchyPrev_,&QPushButton::clicked,this,[this]{browseHierarchy(-1);});connect(hierarchyNext_,&QPushButton::clicked,this,[this]{browseHierarchy(1);});
    ll->addWidget(line());ll->addWidget(label("FILE BOUNDARY","eyebrow"));fileState_=label("No checkpoint opened.","small");fileState_->setWordWrap(true);ll->addWidget(fileState_);split->addWidget(left);
    auto*mid=new QFrame;mid->setObjectName("panel");auto*ml=new QVBoxLayout(mid);atlasLayout_=ml;ml->setContentsMargins(9,9,9,9);ml->setSpacing(8);
    auto*mhead=new QHBoxLayout;auto*viewtitle=new QVBoxLayout;viewtitle->setSpacing(1);auto*vizKicker=label("02 / VISUALIZE","eyebrow");viewtitle->addWidget(vizKicker);secondaryLabels_<<vizKicker;atlasHeading_=label("Spatial architecture","section");viewtitle->addWidget(atlasHeading_);mhead->addLayout(viewtitle);mhead->addStretch();
    auto*group=new QButtonGroup(this);group->setExclusive(true);
    stack_=button("Stack","mode");explode_=button("Exploded","mode");layerButton_=button("Layer","mode");
    for(auto*b:{stack_,explode_,layerButton_}){b->setCheckable(true);group->addButton(b);mhead->addWidget(b);}
    stack_->setChecked(true);stack_->setShortcut(QKeySequence("Alt+1"));explode_->setShortcut(QKeySequence("Alt+2"));layerButton_->setShortcut(QKeySequence("Alt+3"));
    connect(stack_,&QPushButton::clicked,this,[this]{setMode(ViewMode::Stack);});connect(explode_,&QPushButton::clicked,this,[this]{setMode(ViewMode::Exploded);});connect(layerButton_,&QPushButton::clicked,this,[this]{setMode(ViewMode::Layer);});
    auto*fit=button("Fit");fit->setToolTip("Reset camera view");connect(fit,&QPushButton::clicked,this,[this]{viewport_->resetCamera();});mhead->addWidget(fit);ml->addLayout(mhead);
    auto*metricRow=new QHBoxLayout;metrics_=label("— tensors     ·     — layers     ·     — storage","muted");metrics_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);metricRow->addWidget(metrics_,1);
    auto*binary=button("Binary","mode");
    binary->setToolTip("Inspect stored bits of the selected layer (Alt+6)");
    binary->setShortcut(QKeySequence("Alt+6"));
    connect(binary,&QPushButton::clicked,this,[this]{
        if(!model_||jobThread_)return;
        const auto page=inspectBinaryPage(this,*model_,selectedLayer_,selectedTensor_);
        if(page.destination.isEmpty())return;
        runJob("Saving binary edit",[snapshot=*model_,page](const Progress&progress){
            exportBinaryPage(snapshot,page,progress);
        },[this,page](const QString&error){
            if(!error.isEmpty()){fail(error,true);return;}
            QMessageBox::information(this,"Verified copy","Saved and verified "+page.destination+
                "\nThe original is still open. Existing bindings apply only to their original files.");
        });
    });
    metricRow->addWidget(binary);
    focusTensor_=button("Focus tensor","mode");focusTensor_->setAccessibleName("Focus selected tensor");focusTensor_->setToolTip("Focus a tensor chosen in the hierarchy or Layer view (Alt+4). Return to the original model camera.");focusTensor_->setShortcut(QKeySequence("Alt+4"));focusTensor_->setEnabled(false);connect(focusTensor_,&QPushButton::clicked,this,[this]{chooseTensorFocus();});metricRow->addWidget(focusTensor_);focusActions_=button("Actions…","mode");focusActions_->setAccessibleName("Focused atlas local actions");focusActions_->setShortcut(QKeySequence("Ctrl+K"));connect(focusActions_,&QPushButton::clicked,this,[this]{chooseAction();});metricRow->addWidget(focusActions_);focusActions_->hide();canvasFocusButton_=button("Focus canvas","mode");canvasFocusButton_->setCheckable(true);auto*canvasShortcut=new QShortcut(QKeySequence("Alt+5"),this);canvasShortcut->setObjectName("canvasFocusShortcut");canvasShortcut->setContext(Qt::WindowShortcut);canvasShortcut->setAutoRepeat(false);connect(canvasShortcut,&QShortcut::activated,this,[this]{setCanvasFocus(!canvasFocus_);});canvasFocusButton_->setAccessibleName("Toggle full atlas focus");canvasFocusButton_->setToolTip("Maximize actual atlas (Alt+5)");connect(canvasFocusButton_,&QPushButton::clicked,this,[this]{setCanvasFocus(!canvasFocus_);});metricRow->addWidget(canvasFocusButton_);ml->addLayout(metricRow);
    viewport_=new AtlasViewport;viewport_->onPick=[this](int l,int t){if(t>=0)selectTensor(t);else selectLayer(l);};ml->addWidget(viewport_,1);
    auto*strip=new QFrame;focusStrip_=strip;strip->setObjectName("panel");auto*focusRow=new QHBoxLayout(strip);focusRow->setContentsMargins(9,4,9,4);focusRow->setSpacing(8);auto*focusText=new QVBoxLayout;focusText->setSpacing(1);focusTitle_=label("","section");focusTitle_->setAccessibleName("Focused atlas exact selection identity");focusTitle_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);focusReadout_=label("","small");focusReadout_->setAccessibleName("Focused atlas exact storage and sample");focusReadout_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);focusText->addWidget(focusTitle_);focusText->addWidget(focusReadout_);focusRow->addLayout(focusText,1);focusFrame_=button("Frame layer","mode");focusFrame_->setAccessibleName("Frame selected actual layer");connect(focusFrame_,&QPushButton::clicked,this,[this]{setMode(ViewMode::Layer);viewport_->resetCamera();});focusInspect_=button("Inspector","mode");focusInspect_->setAccessibleName("Open exact focused selection details");connect(focusInspect_,&QPushButton::clicked,this,[this]{if(selectedTensor_>=0)chooseTensorFocus();else{setCanvasFocus(false);if(narrow_)showNarrowSide(true);}});focusRow->addWidget(focusFrame_);focusRow->addWidget(focusInspect_);ml->addWidget(strip);strip->hide();
    viewCaption_=label("Stack mode · blocks encode tensor role and logarithmic storage, not inference or neurons.","small");viewCaption_->setWordWrap(true);ml->addWidget(viewCaption_);secondaryLabels_<<viewCaption_;auto*pages=new QHBoxLayout;pageIndicator_=label("","small");prevPage_=button("‹ Prev","mode");nextPage_=button("Next ›","mode");prevPage_->setAccessibleName("Previous layer tensor page");nextPage_->setAccessibleName("Next layer tensor page");connect(prevPage_,&QPushButton::clicked,this,[this]{selectPage(-1);});connect(nextPage_,&QPushButton::clicked,this,[this]{selectPage(1);});spreadControls_=new QWidget;auto*spreadLayout=new QHBoxLayout(spreadControls_);spreadLayout->setContentsMargins(0,0,0,0);spreadLayout->setSpacing(7);
    auto*spreadLabel=label("Separation","small");auto*spread=new QSlider(Qt::Horizontal);spread->setObjectName("atlasSpread");spread->setAccessibleName("Exploded role lane separation");
    spread->setRange(0,100);spread->setValue(58);spread->setSingleStep(2);spread->setPageStep(10);spread->setMaximumWidth(150);spread->setMinimumWidth(64);spreadLabel->setBuddy(spread);
    auto*spreadValue=label("58%","small");spreadLayout->addWidget(spreadLabel);spreadLayout->addWidget(spread);spreadLayout->addWidget(spreadValue);
    connect(spread,&QSlider::valueChanged,this,[this,spreadValue](int n){viewport_->setSeparation(n);spreadValue->setText(QString::number(n)+"%");});
    spreadControls_->hide();pages->addWidget(spreadControls_);pages->addWidget(pageIndicator_);pages->addStretch();pages->addWidget(prevPage_);pages->addWidget(nextPage_);ml->addLayout(pages);updatePageControls();split->addWidget(mid);
    auto*right=new QFrame;inspectorPanel_=right;right->setObjectName("panel");right->setMinimumWidth(265);right->setMaximumWidth(430);auto*outerRight=new QVBoxLayout(right);outerRight->setContentsMargins(5,5,5,5);outerRight->setSpacing(0);auto*scroll=new InspectorScrollArea;scroll->setFrameShape(QFrame::NoFrame);scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);scroll->setAccessibleName("Scrollable selection inspector");inspectorContent_=new QWidget;auto*rl=new QVBoxLayout(inspectorContent_);rl->setContentsMargins(7,7,7,7);rl->setSpacing(8);rl->setSizeConstraint(QLayout::SetNoConstraint);scroll->setInspector(inspectorContent_);outerRight->addWidget(scroll);
    rl->addWidget(label("03 / INSPECT","eyebrow"));inspectorTitle_=label("Selection inspector","section");inspectorTitle_->setWordWrap(true);inspectorTitle_->setTextFormat(Qt::PlainText);inspectorTitle_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);rl->addWidget(inspectorTitle_);selectionTag_=label("NO SELECTION","neutralBadge");rl->addWidget(selectionTag_);inspectorInfo_=label("Select a layer or tensor to view its verified file metadata.","muted");inspectorInfo_->setWordWrap(true);rl->addWidget(inspectorInfo_);
    properties_=new QTableWidget(0,2);properties_->setAccessibleName("Selected tensor properties");properties_->setHorizontalHeaderLabels({"PROPERTY","VALUE"});properties_->horizontalHeader()->setSectionResizeMode(0,QHeaderView::ResizeToContents);properties_->horizontalHeader()->setSectionResizeMode(1,QHeaderView::Stretch);properties_->verticalHeader()->setVisible(false);properties_->setEditTriggers(QAbstractItemView::NoEditTriggers);properties_->setShowGrid(false);properties_->setAlternatingRowColors(true);properties_->setMinimumHeight(138);properties_->setMaximumHeight(225);properties_->setWordWrap(false);rl->addWidget(properties_);
    rl->addWidget(label("Weight sample","section"));heatmap_=new Heatmap;rl->addWidget(heatmap_);sampleText_=label("Read-only bytes, never fabricated values.","small");sampleText_->setWordWrap(true);rl->addWidget(sampleText_);verifySampleButton_=button("Verify && sample chunk");verifySampleButton_->setAccessibleName("Verify and sample chunk");verifySampleButton_->setVisible(false);connect(verifySampleButton_,&QPushButton::clicked,this,[this]{verifySelectedSample();});rl->addWidget(verifySampleButton_);
    rawValues_=new QListWidget;rawValues_->setAccessibleName("First selected tensor values");rawValues_->setFont(uiFont(9,QFont::Normal,true));rawValues_->setMinimumHeight(55);rawValues_->setMaximumHeight(105);rl->addWidget(rawValues_,1);rl->addWidget(line());rl->addWidget(label("FILE & EXPERT OPERATIONS","eyebrow"));bindingText_=label("Load a trusted binding v2 to enable expert export.","small");bindingText_->setWordWrap(true);rl->addWidget(bindingText_);expertOrbit_=button("Explore bound expert orbit…");expertOrbit_->setAccessibleName("Explore bound expert orbit");expertOrbit_->hide();connect(expertOrbit_,&QPushButton::clicked,this,[this]{chooseExpertOrbit();});rl->addWidget(expertOrbit_);probe_=button("Probe expert response…");probe_->setAccessibleName("Probe isolated expert response");probe_->hide();connect(probe_,&QPushButton::clicked,this,[this]{chooseProbe();});rl->addWidget(probe_);widthStudy_=button("Study narrower expert…");widthStudy_->setAccessibleName("Study narrower expert width");widthStudy_->hide();connect(widthStudy_,&QPushButton::clicked,this,[this]{chooseWidthStudy();});rl->addWidget(widthStudy_);interchange_=button("Save standalone expert tensors…");interchange_->setAccessibleName("Portable expert interchange");interchange_->hide();connect(interchange_,&QPushButton::clicked,this,[this]{chooseInterchange();});rl->addWidget(interchange_);quantLens_=button("Inspect quantized weights…");quantLens_->setAccessibleName("Inspect verified NVFP4 weights");quantLens_->hide();connect(quantLens_,&QPushButton::clicked,this,[this]{chooseQuantLens();});rl->addWidget(quantLens_);routedStudy_=button("Compare routed responses…");routedStudy_->setAccessibleName("Compare pinned Granite routed responses");routedStudy_->setToolTip("Read-only diagnosis of the archived Granite Base/Instruct layer on explicit vectors.");routedStudy_->hide();connect(routedStudy_,&QPushButton::clicked,this,[this]{chooseRoutedStudy();});rl->addWidget(routedStudy_);causalReplay_=button("Replay causal block…");causalReplay_->setAccessibleName("Replay first Granite decoder block");causalReplay_->hide();connect(causalReplay_,&QPushButton::clicked,this,[this]{chooseCausalReplay();});rl->addWidget(causalReplay_);tokenScore_=button("Score original token sequence…");tokenScore_->setAccessibleName("Score original Granite token sequence");tokenScore_->hide();connect(tokenScore_,&QPushButton::clicked,this,[this]{chooseTokenScore();});rl->addWidget(tokenScore_);materialize_=button("Combine local shards…");materialize_->setAccessibleName("Combine local shard set into a new checkpoint");materialize_->setToolTip("Copy all indexed tensors to one new SafeTensors file and verify every byte. No new binding is created.");materialize_->hide();connect(materialize_,&QPushButton::clicked,this,[this]{chooseMaterialization();});rl->addWidget(materialize_);olmoeCoverage_=button("Inspect shard coverage…");olmoeCoverage_->setAccessibleName("Inspect verified OLMoE storage coverage");rl->addWidget(olmoeCoverage_);connect(olmoeCoverage_,&QPushButton::clicked,this,&MainWindow::chooseOlmoeCoverage);olmoeExport_=button("Export from verified OLMoE shard…");olmoeExport_->setAccessibleName("Export from OLMoE source shard");rl->addWidget(olmoeExport_);connect(olmoeExport_,&QPushButton::clicked,this,&MainWindow::chooseOlmoeExport);granitePreset_=button("Verify known Granite profile…");granitePreset_->setAccessibleName("Verify known IBM Granite profile");granitePreset_->setToolTip("Match the full file against IBM's pinned public SHA-256; names or lengths alone are insufficient");granitePreset_->hide();connect(granitePreset_,&QPushButton::clicked,this,[this]{chooseGranitePreset();});rl->addWidget(granitePreset_);routerButton_=button("Exchange router + expert slots…");routerButton_->setAccessibleName("Exchange router and expert slots");routerButton_->setToolTip("Reindex two expert IDs and their matching router rows together, in a new checkpoint only");connect(routerButton_,&QPushButton::clicked,this,[this]{chooseReindex();});rl->addWidget(routerButton_);redirect_=button("Redirect router traffic only…");redirect_->setAccessibleName("Redirect router traffic without moving experts");redirect_->hide();connect(redirect_,&QPushButton::clicked,this,[this]{chooseReindex(true);});rl->addWidget(redirect_);transferButton_=button("Compare incoming expert…");transferButton_->setAccessibleName("Compare incoming expert");transferButton_->setToolTip("Review an incoming MOEX archive against this bound target before staging a new file");connect(transferButton_,&QPushButton::clicked,this,[this]{chooseTransfer();});rl->addWidget(transferButton_);split->addWidget(right);
    split->setStretchFactor(0,0);split->setStretchFactor(1,1);split->setStretchFactor(2,0);split->setSizes({264,790,338});
    explorerPanel_->installEventFilter(this);inspectorPanel_->installEventFilter(this);connect(split,&QSplitter::splitterMoved,this,[this](int,int){rememberWideSplit();});
    all->addWidget(body,1);footer_=label("Ready · Open a local file to begin.","footer");footer_->setAccessibleName("Status");all->addWidget(footer_);
}
void MainWindow::refreshHeaderLabels(){if(!brandName_||!modelName_||!subtitle_)return;brandName_->setText(width()<1000?"WEIGHTLAB":"WEIGHTLAB  /  STUDIO");const QString primary=model_?model_->filename:"No model loaded",detail=model_?(model_->architecture.isEmpty()?model_->provenance:model_->architecture):"Select a local checkpoint or expert archive";modelName_->setAccessibleName(primary);modelName_->setToolTip(model_?model_->path:primary);modelName_->setText(modelName_->fontMetrics().elidedText(primary,Qt::ElideMiddle,qMax(1,modelName_->width())));subtitle_->setToolTip(detail);subtitle_->setAccessibleName(detail);subtitle_->setText(subtitle_->fontMetrics().elidedText(detail,Qt::ElideRight,qMax(1,subtitle_->width())));}
void MainWindow::resizeEvent(QResizeEvent*event){QMainWindow::resizeEvent(event);setShortScreen(event->size().height()<680);setNarrowLayout(event->size().width()<970);refreshHeaderLabels();refreshCanvasDetail();QTimer::singleShot(0,this,[this]{refreshHeaderLabels();refreshCanvasDetail();});}
void MainWindow::setNarrowLayout(bool on){
    if(!paneSwitch_||!inspectorPanel_||narrow_==on)return;
    auto*split=qobject_cast<QSplitter*>(explorerPanel_->parentWidget());if(!split)return;
    narrow_=on;paneSwitch_->setVisible(on&&bool(model_)&&!canvasFocus_);regularHero_->setVisible(!on||!model_);
    if(canvasFocus_){restoringWide_=false;split->insertWidget(on?0:2,inspectorPanel_);explorerPanel_->hide();inspectorPanel_->hide();return;}
    if(on){restoringWide_=false;split->insertWidget(0,inspectorPanel_);showNarrowSide(inspectSide_);}
    else{
        restoringWide_=true;split->insertWidget(2,inspectorPanel_);explorerPanel_->show();inspectorPanel_->show();
        const auto saved=wideSplitSizes_;const int oldWidth=savedWideWidth_;auto apply=[this,split,saved,oldWidth]{
            if(narrow_||saved.size()!=3)return;
            split->setSizes({saved[0],qMax(320,saved[1]+width()-oldWidth),saved[2]});
        };
        apply();QTimer::singleShot(0,this,[this,apply]{if(!narrow_&&restoringWide_){apply();restoringWide_=false;rememberWideSplit();}});
    }
}
void MainWindow::rememberWideSplit(){
    if(canvasFocus_||narrow_||restoringWide_||width()<970||!isVisible()||!explorerPanel_||!inspectorPanel_||!explorerPanel_->isVisible()||!inspectorPanel_->isVisible())return;
    auto*s=qobject_cast<QSplitter*>(explorerPanel_->parentWidget());if(!s||s->indexOf(explorerPanel_)!=0||s->indexOf(inspectorPanel_)!=2)return;
    const auto sizes=s->sizes();if(sizes.size()==3&&sizes[0]>0&&sizes[1]>0&&sizes[2]>0){wideSplitSizes_=sizes;savedWideWidth_=width();}
}
bool MainWindow::eventFilter(QObject*o,QEvent*e){
    if((o==explorerPanel_||o==inspectorPanel_)&&e->type()==QEvent::Resize&&!narrow_&&!restoringWide_&&width()>=970){
        rememberWideSplit();QTimer::singleShot(0,this,[this]{rememberWideSplit();});
    }return QMainWindow::eventFilter(o,e);
}
void MainWindow::showNarrowSide(bool inspect){
    if(canvasFocus_)setCanvasFocus(false);
    if(!narrow_)return;
    inspectSide_=inspect;explorerPanel_->setVisible(!inspect);inspectorPanel_->setVisible(inspect);chooseInspect_->setChecked(inspect);chooseExplore_->setChecked(!inspect);
    if(auto*s=qobject_cast<QSplitter*>(explorerPanel_->parentWidget()))s->setSizes({inspect?285:0,inspect?0:250,qMax(320,width()-(inspect?315:280))});
}
#include "inspection/canvas-focus.inc"
void MainWindow::setShortScreen(bool compact){
    if(!atlasLayout_||shortScreen_==compact)return;
    shortScreen_=compact;
    for(auto*w:secondaryLabels_)w->setVisible(!compact);
    headerLayout_->setContentsMargins(compact?13:20,compact?4:12,compact?13:20,compact?4:12);
    controlsLayout_->setContentsMargins(13,compact?3:8,13,compact?3:8);
    bodyLayout_->setContentsMargins(compact?9:14,compact?5:12,compact?9:14,compact?4:10);
    bodyLayout_->setSpacing(compact?4:10);atlasLayout_->setSpacing(compact?3:8);
    viewport_->setMinimumHeight(compact?210:280);
}
void MainWindow::fail(const QString&e,bool dialog){error_=e;footer_->setText("Error · "+e);footer_->setToolTip(e);if(dialog)QMessageBox::warning(this,"WeightLab · cannot continue",e);}
MainWindow::~MainWindow(){waitForSampleWorkers();if(jobThread_){jobCancel_->store(true);jobThread_->wait();delete jobThread_;jobThread_=nullptr;}}
void MainWindow::closeEvent(QCloseEvent*e){cancelSample();if(jobThread_){jobCancel_->store(true);footer_->setText("Cancelling current operation…");e->ignore();return;}QMainWindow::closeEvent(e);}
bool MainWindow::inspectorNoOverlap()const {if(!inspectorContent_||!inspectorContent_->layout())return false;int bottom=-1;auto*l=inspectorContent_->layout();for(int i=0;i<l->count();i++){auto*w=l->itemAt(i)->widget();if(!w||!w->isVisible())continue;auto g=w->geometry();if(g.height()<=0||g.top()<=bottom)return false;bottom=g.bottom();}return true;}
void MainWindow::runJob(const QString&title,std::function<void(const Progress&)> work,std::function<void(const QString&)> finish){
    if(jobThread_){fail("Another file operation is active.",false);return;}
    jobCancel_=std::make_shared<std::atomic_bool>(false);auto cancel=jobCancel_;
    auto*dialog=new QProgressDialog(title,"Cancel",0,1000,this);dialog->setWindowTitle("WeightLab · local operation");dialog->setWindowModality(Qt::WindowModal);dialog->setAutoClose(false);dialog->setAutoReset(false);dialog->setMinimumDuration(0);dialog->setValue(0);dialog->setAccessibleName("Local operation progress");dialog->show();
    connect(dialog,&QProgressDialog::canceled,this,[cancel]{cancel->store(true);});
    auto failure=std::make_shared<QString>();QPointer<QProgressDialog> guard(dialog);
    IoMetrics* metrics=ioMetrics();
    auto*thread=QThread::create([this,guard,cancel,failure,metrics,work=std::move(work)](){
      struct MetricsGuard{explicit MetricsGuard(IoMetrics*m){setIoMetrics(m);}~MetricsGuard(){setIoMetrics(nullptr);}} metricsGuard(metrics);
      QElapsedTimer elapsed;elapsed.start();
      Progress progress=[this,guard,cancel,&elapsed](const QString&stage,U64 done,U64 total){
        if(cancel->load())return false;
        if(elapsed.elapsed()>=80||done==0||done==total){elapsed.restart();int v=total?int(qMin(1000.0,1000.0*double(done)/double(total))):0;QMetaObject::invokeMethod(this,[guard,stage,v]{if(guard){guard->setLabelText(stage);guard->setValue(v);}},Qt::QueuedConnection);}return !cancel->load();
      };
      try{work(progress);}catch(const std::exception&e){*failure=QString::fromUtf8(e.what());}
    });jobThread_=thread;
    connect(thread,&QThread::finished,this,[this,thread,dialog,failure,finish=std::move(finish)](){jobThread_=nullptr;jobCancel_.reset();dialog->close();dialog->deleteLater();thread->deleteLater();finish(*failure);});
    thread->start();
}
void MainWindow::installModel(std::unique_ptr<Model> next){cancelSample();model_=std::move(next);workspacePages_->setCurrentIndex(1);workspaceHeading_->setText("Inspect architecture");bindButton_->show();exportButton_->show();paneSwitch_->setVisible(narrow_&&!canvasFocus_);regularHero_->setVisible(!narrow_);binding_.reset();fixture_=false;selectedLayer_=model_->layers.firstKey();for(int l:model_->layers.keys())if(l>=0){selectedLayer_=l;break;}selectedTensor_=-1;error_.clear();viewport_->setModel(model_.get());viewport_->setMode(ViewMode::Stack);stack_->setChecked(true);treeRebuild();renderDetails();updateStatus();annotateSelection();footer_->setText(QString("Opened %1 · %2 tensors · original unchanged").arg(model_->filename).arg(model_->tensors.size()));}
bool MainWindow::openModel(const QString&path,bool dialog){
    try{installModel(std::make_unique<Model>(loadModel(path)));return true;}catch(const std::exception&e){fail(QString::fromUtf8(e.what()),dialog);return false;}}
void MainWindow::openModelAsync(const QString&path,std::function<void(bool)>done){
    auto next=std::make_shared<std::unique_ptr<Model>>();
    runJob("Opening local checkpoint…",[next,path](const Progress&p){*next=std::make_unique<Model>(loadModel(path,p));},[this,next,done=std::move(done)](const QString&e){bool ok=e.isEmpty()&&bool(*next);if(ok)installModel(std::move(*next));else fail(e.isEmpty()?"Open canceled":e,false);if(done)done(ok);});
}
void MainWindow::openBindingAsync(const QString&path,bool dialog,std::function<void(bool)>done){
    if(!model_||!model_->editableCheckpoint()){fail("Open a full single-file checkpoint, not a standalone expert interchange",dialog);if(done)done(false);return;}
    if(jobThread_){fail("Another file operation is active.",dialog);if(done)done(false);return;}
    footer_->setText("Verifying binding against checkpoint SHA-256…");
    auto next=std::make_shared<std::unique_ptr<Binding>>();const QString source=model_->path;
    runJob("Verifying binding…",[next,path,source](const Progress&progress){
      auto candidate=std::make_unique<Binding>(readBinding(path));
      require(hashFile(source,progress)==candidate->sha,"Binding does not match checkpoint bytes");
      *next=std::move(candidate);
    },[this,next,source,dialog,done=std::move(done)](const QString&e){
      if(!e.isEmpty()||!*next){fail(e.isEmpty()?"Binding canceled":e,dialog);if(done)done(false);return;}
      if(!model_||model_->path!=source||!model_->editableCheckpoint()){fail("Checkpoint changed while verifying binding",dialog);if(done)done(false);return;}
      binding_=std::move(*next);error_.clear();updateStatus();footer_->setText("Binding digest verified · exact export validates full operator layout");
      if(done)done(true);
    });
}
void MainWindow::saveArchiveAsync(const QString&path,int slot,bool dialog,std::function<void(bool)>done){
    if(!model_||!binding_){fail("Load matching checkpoint and binding first",dialog);if(done)done(false);return;}
    if(jobThread_){fail("Another file operation is active.",dialog);if(done)done(false);return;}
    footer_->setText("Planning and hashing expert · input file stays unchanged…");
    auto model=std::make_shared<Model>(*model_);auto binding=std::make_shared<Binding>(*binding_);auto result=std::make_shared<ExportResult>();
    runJob("Verifying and exporting exact expert…",[model,binding,result,path,slot](const Progress&p){
      *result=exportExpertMoex(*model,*binding,slot,path,p);
    },[this,result,slot,dialog,done=std::move(done)](const QString&e){
      if(!e.isEmpty()){fail(e,dialog);if(e.contains("changed",Qt::CaseInsensitive)||e.contains("digest",Qt::CaseInsensitive))invalidateSample(e);if(done)done(false);return;}
      error_.clear();footer_->setText(QString("Verified MOEX v2 · %1 chunks · %2").arg(result->chunks).arg(humanBytes(result->bytes)));footer_->setToolTip("SHA-256 "+result->fileHash);
      if(dialog){QMessageBox::information(this,"MOEX export verified",QString("Expert %1 exported to:\n%2\n\nReadback verified %3 chunks.\nSHA-256: %4").arg(slot).arg(result->path).arg(result->chunks).arg(result->fileHash));}
      if(done)done(true);
    });
}
bool MainWindow::openBinding(const QString&path,bool dialog){
    bool finished=false,ok=false;QEventLoop loop;
    openBindingAsync(path,dialog,[&](bool result){ok=result;finished=true;if(loop.isRunning())loop.quit();});
    if(!finished)loop.exec();
    return ok;
}
bool MainWindow::saveArchive(const QString&path,int slot,bool dialog){
    bool finished=false,ok=false;QEventLoop loop;
    saveArchiveAsync(path,slot,dialog,[&](bool result){ok=result;finished=true;if(loop.isRunning())loop.quit();});
    if(!finished)loop.exec();
    return ok;
}
#include "inspection/tensor-focus.inc"
#include "views/catalog/evidence-view.inc"
#include "views/transfer/probe-view.inc"
#include "views/transfer/width-study-view.inc"
#include "views/inspection/expert-orbit-view.inc"
#include "views/routing/routed-study-view.inc"
#include "views/scoring/causal-view.inc"
#include "views/routing/route-field-view.inc"
#include "views/scoring/full-score-view.inc"
#include "views/scoring/token-contrast-view.inc"
#include "views/scoring/foreign-token-view.inc"
#include "views/routing/router-factorial-view.inc"

#include "views/routing/router-bias-view.inc"
#include "views/transfer/exact-fold-view.inc"
#include "views/inspection/quant-lens-view.inc"
#include "views/transfer/interchange-view.inc"
#include "views/inspection/linked-atlas-view.inc"
#include "views/kimi/kimi-latent-view.inc"
#include "views/kimi/kimi-capsule-view.inc"
#include "views/kimi/kimi-budget-view.inc"
#include "views/models/qwen36-view.inc"
#include "views/kimi/kimi-local-fold-view.inc"
#include "views/kimi/kimi-wrapper-view.inc"
#include "views/kimi/kimi-mixture-view.inc"
#include "views/kimi/kimi-wrapper-receiver-view.inc"
#include "views/kimi/kimi-block-view.inc"
#include "views/kimi/kimi-preflight-view.inc"
#include "views/catalog/catalog-view.inc"
#include "app/offline-guide-reader.inc"
#include "views/app/workflow-guide-view.inc"
#include "views/scoring/cohort-view.inc"
#include "views/routing/policy-cohort-view.inc"
#include "views/models/olmoe-view.inc"
#include "views/models/olmoe-coverage-view.inc"
#include "views/transfer/coordinate-view.inc"
#include "views/transfer/derived-view.inc"
#include "views/app/workspace-scope-view.inc"
#include "views/app/expert-translation.inc"
#include "views/app/action-picker.inc"
void MainWindow::chooseFile(){auto p=QFileDialog::getOpenFileName(this,"Open checkpoint",QString(),"Model files (*.safetensors *.safetensors.index.json *.gguf *.moex);;WeightLab evaluation report (*.json);;All files (*)");if(p.isEmpty())return;if(p.endsWith(".safetensors.index.json",Qt::CaseInsensitive)){chooseIndexMode(p);return;}if(p.endsWith(".json",Qt::CaseInsensitive)){try{showEvidenceDialog(readEvidence(p),this);}catch(const std::exception&e){fail(QString::fromUtf8(e.what()),true);}return;}openModelAsync(p);}
void MainWindow::chooseGranitePreset(){
    if(!model_||model_->stale||!knownGraniteCandidate(*model_))return;
    bool ok=false;int initial=selectedLayer_>=0&&selectedLayer_<24?selectedLayer_:0;int layer=QInputDialog::getInt(this,"Known IBM Granite 3.1 1B A400M Instruct","Hash the full local file and verify the selected expert layer:",initial,0,23,1,&ok);
    if(!ok)return;
    auto p=model_->path;auto result=std::make_shared<Binding>();
    runJob("Verifying pinned Granite weights…",[=](const Progress&pg){*result=knownGraniteBinding(p,layer,pg);},[=](const QString&e){if(!e.isEmpty()){fail(e,false);return;}
        binding_=std::make_unique<Binding>(*result);updateStatus();footer_->setText("Pinned IBM Granite Instruct SHA and fused expert roles verified · choose Export expert");
        QMessageBox done(QMessageBox::Information,"Known Granite profile verified","The complete local checkpoint matches IBM’s pinned revision. The fused gate, up and down ranges and router axes match layer "+QString::number(layer)+".",QMessageBox::Ok,this);
        done.setInformativeText("The binding represents this file only. It does not prove compatibility with the Base model or any other checkpoint.");
        auto*copy=done.addButton("Copy binding JSON",QMessageBox::ActionRole);done.exec();if(done.clickedButton()==copy)QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(result->source).toJson()));
    });
}
void MainWindow::chooseBinding(){if(!model_||!model_->editableCheckpoint())return;auto p=QFileDialog::getOpenFileName(this,"Open trusted WeightLab binding",QString(),"WeightLab binding (*.json)");if(p.isEmpty()||!model_)return;openBindingAsync(p,false);}
void MainWindow::chooseExport(){if(!binding_)return;bool ok=false;int initial=0;if(selectedTensor_>=0){const auto&t=model_->tensors[selectedTensor_];if(t.scope=="Language layer"&&t.layer==binding_->layer&&t.expert>=0&&t.expert<binding_->count)initial=t.expert;}
    int slot=QInputDialog::getInt(this,"Export bound expert",QString("Exact source layer %1 · choose expert ID (0–%2)").arg(binding_->layer).arg(binding_->count-1),initial,0,binding_->count-1,1,&ok);if(!ok)return;auto path=QFileDialog::getSaveFileName(this,"Save new MOEX expert",QString("layer-%1-expert-%2.moex").arg(binding_->layer).arg(slot),"WeightLab expert archive (*.moex)",nullptr,QFileDialog::DontConfirmOverwrite);if(path.isEmpty())return;saveArchiveAsync(path,slot,true);}
#include "views/routing/router-dialog.inc"
void MainWindow::chooseTransfer(){
    if(!model_||!binding_||model_->stale)return;
    const QString src=QFileDialog::getOpenFileName(this,"Select incoming expert archive",QString(),"WeightLab MOEX (*.moex)");
    if(src.isEmpty())return;
    bool ok=false;const int slot=QInputDialog::getInt(this,"Target expert slot",QString("Replace the exact projections in a new copy of layer %1, expert:").arg(binding_->layer),0,0,binding_->count-1,1,&ok);
    if(!ok)return;
    auto plan=std::make_shared<TransferPlan>();const Binding binding=*binding_;const QString target=model_->path;
    runJob("Comparing expert and target…",[=](const Progress&progress){*plan=transferExpert(src,target,binding,slot,{},{},progress);},
        [=](const QString&error){if(!error.isEmpty()){fail(error,false);return;}
        TransferReview review(*plan,QFileInfo(src).fileName(),QFileInfo(target).fileName(),this);
        if(review.exec()!=QDialog::Accepted||!plan->allowed)return;
        auto output=QFileDialog::getSaveFileName(this,"Save new verified checkpoint",QFileInfo(target).completeBaseName()+QString("-expert-%1.safetensors").arg(slot),"SafeTensors (*.safetensors)",nullptr,QFileDialog::DontConfirmOverwrite);
        if(output.isEmpty())return;
        auto result=std::make_shared<TransferPlan>();const QString manifest=plan->manifest;
        runJob("Staging a new checkpoint copy…",[=](const Progress&progress){*result=transferExpert(src,target,binding,slot,output,manifest,progress);},
          [=](const QString&problem){if(!problem.isEmpty()){fail(problem,false);return;}
             footer_->setText("Verified new checkpoint · originals and router unchanged");
             QMessageBox receipt(QMessageBox::Information,"Checkpoint copy verified","New file: "+result->output+"\nSHA-256: "+result->outputSha+"\nNo training or quality claim.",QMessageBox::Ok,this);
             receipt.setInformativeText("The old binding identifies the original file. The updated binding pins this output; it does not verify model behavior.");
             receipt.setDetailedText(QString::fromUtf8(QJsonDocument(result->json()).toJson()));
             auto*copyBinding=receipt.addButton("Copy updated binding JSON",QMessageBox::ActionRole);
             receipt.exec();if(receipt.clickedButton()==copyBinding){auto outBinding=binding.source;outBinding["sha256"]=result->outputSha;QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(outBinding).toJson(QJsonDocument::Indented)));}});
    });
}
void MainWindow::setMode(ViewMode mode){if(mode==ViewMode::Stack)stack_->setChecked(true);else if(mode==ViewMode::Exploded)explode_->setChecked(true);else layerButton_->setChecked(true);
    viewport_->setMode(mode);viewCaption_->setText(mode==ViewMode::Layer?"Layer mode · individual tensor blocks, logarithmic stored-byte heights · click to inspect.":mode==ViewMode::Exploded?"Exploded mode · read top to bottom, then across banks. Each colored block is a stored role; empty lanes stay empty.":"Stack mode · compact layer-role blocks, logarithmic storage depth; no inferred activations.");
    if(model_&&mode==ViewMode::Layer&&!model_->layers.contains(selectedLayer_)){selectLayer(model_->layers.firstKey());}updatePageControls();}
void MainWindow::selectPage(int delta){if(!model_||!model_->layers.contains(selectedLayer_))return;const auto&ids=model_->layers[selectedLayer_];int current=ids.indexOf(selectedTensor_);int page=current<0?0:current/96;int target=qBound(0,page+delta,(ids.size()-1)/96);selectTensor(ids[target*96]);}
void MainWindow::updatePageControls(){if(!pageIndicator_)return;if(spreadControls_)spreadControls_->setVisible(model_&&viewport_&&viewport_->viewMode()==ViewMode::Exploded);bool show=model_&&viewport_&&viewport_->viewMode()==ViewMode::Layer&&model_->layers.contains(selectedLayer_)&&model_->layers[selectedLayer_].size()>96;pageIndicator_->setVisible(show);prevPage_->setVisible(show);nextPage_->setVisible(show);if(show){const auto&ids=model_->layers[selectedLayer_];int i=ids.indexOf(selectedTensor_),page=i<0?0:i/96;int total=(ids.size()+95)/96;pageIndicator_->setText(QString("Page %1/%2 · tensors %3–%4 of %5").arg(page+1).arg(total).arg(page*96+1).arg(qMin((page+1)*96,ids.size())).arg(ids.size()));prevPage_->setEnabled(page>0);nextPage_->setEnabled(page+1<total);}}
void MainWindow::selectLayer(int l){if(!model_||!model_->layers.contains(l))return;cancelSample();selectedLayer_=l;selectedTensor_=-1;renderDetails();annotateSelection();}
void MainWindow::selectTensor(int i){if(!model_||i<0||i>=model_->tensors.size())return;selectedTensor_=i;selectedLayer_=model_->tensors[i].group;renderDetails();annotateSelection();}
#include "inspection/hierarchy.inc"
void MainWindow::cancelSample(){++sampleGeneration_;if(sampleCancel_){sampleCancel_->store(true);sampleCancel_.reset();}}
void MainWindow::waitForSampleWorkers(){
    cancelSample();
    auto threads=sampleThreads_;
    sampleThreads_.clear();
    for(auto*thread:threads){thread->disconnect(this);thread->wait();delete thread;}
}
void MainWindow::startSampleWorker(int ti){
    cancelSample();
    if(!model_||ti<0||ti>=model_->tensors.size()||model_->stale)return;
    const quint64 gen=sampleGeneration_;
    auto cancel=std::make_shared<std::atomic_bool>(false);
    sampleCancel_=cancel;
    auto snapshot=std::make_shared<Model>(*model_);
    snapshot->tensors.detach();
    snapshot->shards.detach();
    snapshot->layers.clear();
    snapshot->layerStats.clear();
    snapshot->roleCounts.clear();
    snapshot->scopedLabels.clear();
    sampleText_->setText("Verifying and sampling bytes…");
    auto*thread=QThread::create([this,snapshot,ti,gen,cancel](){
        Sample result;
        QString error;
        Progress progress=[cancel](const QString&,U64,U64){return !cancel->load();};
        try{result=sample(*snapshot,ti,768,progress);}catch(const std::exception&e){error=QString::fromUtf8(e.what());}
        QMetaObject::invokeMethod(this,[this,gen,result=std::move(result),error=std::move(error)](){
            if(gen!=sampleGeneration_)return;
            if(error=="Cancelled")return;
            if(error.isEmpty())showSample(result);
            else invalidateSample(error);
        },Qt::QueuedConnection);
    });
    sampleThreads_.append(thread);
    connect(thread,&QThread::finished,this,[this,thread](){sampleThreads_.removeOne(thread);thread->deleteLater();});
    thread->start();
}
void MainWindow::renderDetails(){cancelSample();focusSample_.clear();properties_->setRowCount(0);rawValues_->clear();heatmap_->clear();verifySampleButton_->setVisible(false);auto put=[this](QString name,QString value){int r=properties_->rowCount();properties_->insertRow(r);auto*a=new QTableWidgetItem(name),*b=new QTableWidgetItem(value);a->setForeground(QBrush(Muted));b->setToolTip(value);properties_->setItem(r,0,a);properties_->setItem(r,1,b);properties_->setRowHeight(r,24);};
    if(!model_){inspectorTitle_->setText("Selection inspector");selectionTag_->setText("NO SELECTION");inspectorInfo_->setText("Select a layer or tensor after opening a checkpoint.");sampleText_->setText("Read-only bytes, no fabricated values.");return;}
    if(selectedTensor_>=0){const auto&t=model_->tensors[selectedTensor_];inspectorTitle_->setText(trimmed(t.name,88));inspectorTitle_->setToolTip(t.name);selectionTag_->setText(t.role.toUpper()+"  /  "+t.dtype);inspectorInfo_->setText(((t.scope=="Language layer"||t.scope=="Encoder block"||t.scope=="Decoder block")?model_->groupLabel(t.group):t.scope)+(t.expert>=0?QString(" · Expert %1").arg(t.expert):"")+"\n"+t.roleEvidence);
      put("Shape",shapeString(t.shape));put("Elements",QString::number(t.elements));put("Precision",t.dtype);put("Stored bytes",humanBytes(t.bytes));put("File offset",QString::number(t.offset));if(t.shard>=0&&t.shard<model_->shards.size())put("Shard",model_->shards[t.shard].name);put("Storage unit",QString("%1 B / %2 elems").arg(t.unitBytes).arg(t.blockElements));put("Scope",t.scope);
      if(model_->stale)sampleText_->setText("Source changed. Reopen before sampling.");else{verifySampleButton_->setVisible(true);startSampleWorker(selectedTensor_);}
    }else{inspectorTitle_->setText(model_->groupLabel(selectedLayer_));inspectorTitle_->setToolTip("");selectionTag_->setText("LAYER · STORED TENSORS");const auto&ids=model_->layers[selectedLayer_];const auto&summary=model_->layerStats[selectedLayer_];U64 n=summary.elements,bytes=summary.bytes;const auto&roles=summary.roleCounts;inspectorInfo_->setText("Select an individual tensor in the hierarchy or isolated Layer view.");put("Tensor count",QString::number(ids.size()));put("Stored elements",QString::number(n));put("Storage",humanBytes(bytes));for(auto it=roles.begin();it!=roles.end();it++)put(it.key(),QString::number(it.value()));sampleText_->setText("Choose a tensor to see its actual, bounded prefix.");}
}
void MainWindow::showSample(const Sample&s){focusSample_.clear();if(!s.values.isEmpty()){const auto z=s.values.first();focusSample_=s.rawBytes?QString("raw byte[0] = 0x%1").arg(int(z),2,16,QChar('0')).toUpper():QString("prefix[0] = %1").arg(std::isfinite(z)?QString::number(z,'g',12):QString("non-finite"));}refreshCanvasDetail();heatmap_->setSample(s);rawValues_->clear();const bool verifiedMoex=model_&&(model_->verifiedArchive||model_->derivedOperator||model_->kimiLatentCapsule||model_->kimiResidualWrapper||model_->kimiMixture);sampleText_->setText(s.description+(s.nonFinite?QString(" · %1 non-finite").arg(s.nonFinite):"")+(verifiedMoex?(s.rehashed?" · chunk digest reverified":" · verified at open"):""));for(int i=0;i<qMin(32,s.values.size());i++)rawValues_->addItem(QString("%1   %2").arg(i,4,10,QChar('0')).arg(s.rawBytes?QString("0x%1").arg(int(s.values[i]),2,16,QChar('0')).toUpper():QString::number(s.values[i],'g',9)));}
void MainWindow::invalidateSample(const QString&e){cancelSample();focusSample_.clear();heatmap_->clear();rawValues_->clear();sampleText_->setText("Source unavailable: "+e);verifySampleButton_->setVisible(false);if(model_){model_->stale=true;model_->verifiedArchive=false;model_->clearVerificationCache();binding_.reset();updateStatus();refreshCanvasDetail();}footer_->setText("Source invalidated · reopen checkpoint to continue");}
void MainWindow::verifySelectedSample(){if(!model_||selectedTensor_<0||model_->stale)return;auto snapshot=std::make_shared<Model>(*model_);int ti=selectedTensor_;auto result=std::make_shared<Sample>();
    runJob("Rechecking local sample…",[snapshot,ti,result](const Progress&p){*result=sample(*snapshot,ti,768,p,SampleVerifyMode::FullRehash);},[this,result](const QString&e){if(e.isEmpty())showSample(*result);else if(e=="Cancelled")footer_->setText("Sample canceled");else invalidateSample(e);});}
void MainWindow::updateStatus(){const auto scope=workspaceScope(model_.get(),binding_.get(),model_&&knownRoutedBase(*model_),model_&&knownGraniteCandidate(*model_));scopeButton_->setAccessibleDescription(scope.title+". "+scope.present+" "+scope.missing);scopeButton_->setToolTip(scope.title+" · File scope and available actions (Alt+F)");const bool writable=binding_&&binding_->source["profile"]!=ArchiveOnlyProfile;if(olmoeCoverage_)olmoeCoverage_->setVisible(model_&&!model_->stale&&model_->readOnlySourceShard);if(olmoeExport_)olmoeExport_->setVisible(model_&&!model_->stale&&model_->readOnlySourceShard);if(tokenScore_)tokenScore_->setVisible(model_&&knownRoutedBase(*model_));if(causalReplay_)causalReplay_->setVisible(model_&&knownRoutedBase(*model_));if(expertOrbit_)expertOrbit_->setVisible(model_&&model_->editableCheckpoint()&&bool(binding_));if(widthStudy_)widthStudy_->setVisible(model_&&model_->canProbe());if(quantLens_)quantLens_->setVisible(model_&&canQuantLens(*model_));if(routedStudy_)routedStudy_->setVisible(model_&&knownRoutedBase(*model_));if(focusTensor_)focusTensor_->setEnabled(model_&&!model_->stale&&selectedTensor_>=0);if(redirect_)redirect_->setVisible(model_&&model_->editableCheckpoint()&&writable&&binding_->count>1);if(probe_)probe_->setVisible(model_&&model_->canProbe());if(interchange_){interchange_->setVisible(model_&&!model_->stale&&(model_->verifiedArchive||model_->expertInterchange));interchange_->setText(model_&&model_->expertInterchange?"Restore original .moex…":"Save standalone expert tensors…");}if(materialize_)materialize_->setVisible(model_&&!model_->stale&&!model_->shards.isEmpty());if(granitePreset_)granitePreset_->setVisible(model_&&!model_->stale&&knownGraniteCandidate(*model_));if(routerButton_)routerButton_->setEnabled(model_&&model_->editableCheckpoint()&&writable&&binding_->count>1);if(transferButton_)transferButton_->setEnabled(model_&&model_->editableCheckpoint()&&writable);if(!model_){bindButton_->setEnabled(false);exportButton_->setEnabled(false);return;}
    refreshHeaderLabels();QTimer::singleShot(0,this,[this]{refreshHeaderLabels();});
    sourceBadge_->setText(model_->stale?"SOURCE CHANGED · REOPEN":fixture_?"SYNTHETIC TEST FIXTURE":model_->kimiMixture?"KIMI COMPOSITION · V6":model_->kimiResidualWrapper?"KIMI WRAPPER · V5":model_->kimiLatentCapsule?"KIMI LATENT · V4":model_->derivedOperator?"DERIVED EXPERT · V3":model_->expertInterchange?"STANDALONE EXPERT":model_->verifiedArchive?"MOEX V2 · VERIFIED":model_->format.toUpper()+" · LOCAL");sourceBadge_->setToolTip(scope.title+" · "+scope.present);fileState_->setText(model_->format+" · "+humanBytes(model_->fileBytes)+"\n"+(model_->stale?"Current file no longer matches opened identity.":model_->verifiedArchive?"All chunks verified at open; each viewed chunk rechecked.":"Metadata and byte ranges validated; no model inference."));
    metrics_->setText(QString("%1 tensors     ·     %2 %3     ·     %4 stored elements     ·     %5").arg(model_->tensors.size()).arg(model_->layers.size()-(model_->layers.contains(-1)?1:0)).arg(model_->format=="MOEX v2"?"source layer represented":model_->scopedLabels.isEmpty()?"language layers":"scoped layer groups").arg(humanCount(model_->elements)).arg(humanBytes(model_->storageBytes)));
    if(model_->derivedOperator&&!model_->stale){fileState_->setText("Three matrix digests verified. Source and receiver lineage requires a separate replay.");metrics_->setText("Standalone derived SwiGLU · no checkpoint slot or router");}
    if(model_->expertInterchange&&!model_->stale){fileState_->setText("SafeTensors · expert interchange label\nStored ranges checked; complete MOEX identity is checked on restore.");metrics_->setText(QString("%1 stored tensor roles  ·  %2 payload  ·  no router or checkpoint binding").arg(model_->tensors.size()).arg(humanBytes(model_->storageBytes)));}
    if(!model_->shards.isEmpty()&&!model_->stale)fileState_->setText(QString("%1 local shards · %2 indexed storage\nSelected-shard headers are rechecked before preview; payloads are not authenticated.").arg(model_->shards.size()).arg(humanBytes(model_->storageBytes)));
    bindButton_->setEnabled(model_->editableCheckpoint());exportButton_->setEnabled(model_->editableCheckpoint()&&bool(binding_));
    if(model_->readOnlySourceShard){fileState_->setText("OLMoE shard 3 of 3 · header matched, source bytes verified on expert export");bindingText_->setText("Export-only · no target or router edits. Keep the pinned config.json and model.safetensors.index.json beside this local shard.");}
    else if(model_->kimiMixture)bindingText_->setText("Two-slot Kimi source composition. Caller coefficients only; source parent replay separate. No target binding or staging.");
    else if(model_->kimiResidualWrapper)bindingText_->setText("Derived Kimi external wrapper. Standalone integrity is not original adapter replay. No target binding or staging.");
    else if(model_->kimiLatentCapsule)bindingText_->setText("Pinned Kimi latent archive. Use File scope to verify local originals or probe the saved source. No target binding or staging.");
    else if(model_->derivedOperator)bindingText_->setText("Derived coordinate operator, not a model. Use Ctrl+K → Replay derived expert provenance with the two original archives. No checkpoint binding or staging.");
    else if((binding_&&binding_->source["profile"]==ArchiveOnlyProfile)||(model_->verifiedArchive&&model_->archiveManifest["source"].toObject()["profile"]==ArchiveOnlyProfile))bindingText_->setText("Export-only SwiGLU archive profile. Inspect, probe or exchange the stored expert; target staging and router edits are unavailable.");
    else if(binding_)bindingText_->setText(QString("SHA-256 matched · layer %1 · %2 experts · %3\nExport an expert, or compare an incoming archive before staging a new checkpoint.").arg(binding_->layer).arg(binding_->count).arg(binding_->precision));else if(model_->expertInterchange)bindingText_->setText("Standalone expert tensors, not a target model. Restore original .moex verifies all roles and the archived digest; checkpoint binding is unavailable.");else if(model_->verifiedArchive)bindingText_->setText("MOEX v2 inspected. To compare, open the target checkpoint, load its binding and choose Compare incoming expert.");else bindingText_->setText("Load a trusted binding v2. Unsupported graph, slots and sidecars are refused.");
}
void MainWindow::chooseMaterialization(){
    if(!model_||model_->stale||model_->shards.isEmpty())return;
    QMessageBox review(QMessageBox::Information,"Combine local shards",QString("Copy %1 tensors (%2) from %3 local shards to a new single-file SafeTensors checkpoint?").arg(model_->tensors.size()).arg(humanBytes(model_->storageBytes)).arg(model_->shards.size()),QMessageBox::NoButton,this);
    review.setInformativeText("All stored payload bytes, dtypes and dimensions will be verified. The header/order may change. No identity or expert binding is inferred. Inputs remain untouched.");
    auto*go=review.addButton("Choose new file…",QMessageBox::AcceptRole);review.addButton(QMessageBox::Cancel);review.exec();if(review.clickedButton()!=go)return;
    auto dest=QFileDialog::getSaveFileName(this,"Save one new SafeTensors file",{},"SafeTensors (*.safetensors)",nullptr,QFileDialog::DontConfirmOverwrite);if(dest.isEmpty())return;
    auto snapshot=std::make_shared<Model>(*model_);auto receipt=std::make_shared<QJsonObject>();
    runJob("Combining and verifying all shards…",[=](const Progress&pg){*receipt=materializeSet(*snapshot,dest,pg);},[=](const QString&e){
        if(!e.isEmpty()){fail(e,false);return;}footer_->setText("Verified every tensor · new file: "+QFileInfo(dest).fileName());
        QMessageBox done(QMessageBox::Information,"Single-file copy verified",QString("%1 original tensor payloads matched. Sources remained read-only.").arg(receipt->value("tensors").toInt()),QMessageBox::NoButton,this);
        done.setInformativeText("Output SHA-256: "+receipt->value("outputSHA256").toString());
        auto*open=done.addButton("Open new file",QMessageBox::AcceptRole);auto*copy=done.addButton("Copy receipt",QMessageBox::ActionRole);done.addButton(QMessageBox::Close);
        done.exec();if(done.clickedButton()==open)openModelAsync(dest);else if(done.clickedButton()==copy)QApplication::clipboard()->setText(QString::fromUtf8(QJsonDocument(*receipt).toJson(QJsonDocument::Indented)));
    });
}
void MainWindow::setFixtureBadge(bool v){fixture_=v;updateStatus();}
}

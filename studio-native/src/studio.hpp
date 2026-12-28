#include "kimi-preflight.hpp"
#include <QtWidgets/QSlider>
#pragma once
#include "core.hpp"
#include "catalog.hpp"
#include "quant-lens.hpp"
#include <QtWidgets/QApplication>
#include <QtWidgets/QMainWindow>
#include <QtWidgets/QWidget>
#include <QtWidgets/QLabel>
#include <QtWidgets/QPushButton>
#include <QtWidgets/QLineEdit>
#include <QtWidgets/QTreeWidget>
#include <QtWidgets/QTableWidget>
#include <QtWidgets/QListWidget>
#include <QtGui/QPolygonF>
#include <QtGui/QMouseEvent>
#include <QtGui/QWheelEvent>
#include <QtGui/QKeyEvent>
#include <memory>
#include <atomic>
#include <QtCore/QThread>
#include <QtWidgets/QProgressDialog>
#include <QtWidgets/QStackedWidget>
#include <QtGui/QVector3D>
#include <functional>
namespace wl {
struct BinaryPage;
enum class ViewMode { Stack, Exploded, Layer };
struct AtlasCamera {float yaw=-.65f,pitch=.43f,zoom=1.f;};
class AtlasViewport final:public QWidget {
public:
    explicit AtlasViewport(QWidget*parent=nullptr);
    void setModel(const Model*);
    void setSelection(int layer,int tensor);
    void setMode(ViewMode);
    void resetCamera();
    void setSeparation(int);
    int separation()const{return separation_;}
    ViewMode viewMode()const{return mode_;}
    float zoom() const {return zoom_;}
    float yaw() const {return yaw_;}
    AtlasCamera camera()const{return {yaw_,pitch_,zoom_};}
    void adoptCamera(AtlasCamera);
    std::function<void(AtlasCamera)> onCamera;
    int visibleBoxCount()const{return visibleBoxes_;}
    QRectF topologyBounds()const{return dataBounds_;}
    bool visibleTensor(int i)const{return visibleTensorIds_.contains(i);}
    std::function<void(int,int)> onPick;
protected:
    void paintEvent(QPaintEvent*)override;
    void mousePressEvent(QMouseEvent*)override;
    void mouseMoveEvent(QMouseEvent*)override;
    void mouseReleaseEvent(QMouseEvent*)override;
    void wheelEvent(QWheelEvent*)override;
    void keyPressEvent(QKeyEvent*)override;
private:
    struct Hit {QPolygonF polygon;int layer,tensor;QString label;};
    const Model* model_=nullptr;
    int layer_=-2,tensor_=-1,visibleBoxes_=0;
    ViewMode mode_=ViewMode::Stack;
    int separation_=58;
    float yaw_=-.65f,pitch_=.43f,zoom_=1.f;
    QPoint last_,press_;
    bool dragging_=false;
    const Hit* hitAt(QPoint)const;
    QRect paintHitClip_;
    QVector<QRectF> annotationOcclusion_;
    QVector<Hit>hits_;
    QRectF dataBounds_;
    QSet<int> visibleTensorIds_;
};
class Heatmap final:public QWidget {
public:
    explicit Heatmap(QWidget*p=nullptr);
    void setSample(const Sample&sample);
    void clear();
protected:void paintEvent(QPaintEvent*)override;
private:Sample sample_;
};
void showKimiBudgetResults(const QJsonObject&,QWidget*parent=nullptr);
void showQwenSourceReceipt(const QJsonObject&,QWidget*parent=nullptr);
void showQwenProbeResults(const QJsonObject&,QWidget*parent=nullptr,int initialVector=0,int initialCoordinate=0);
void showKimiLocalFoldReceipt(const QJsonObject&,QWidget*parent=nullptr);
void showKimiRayProof(const QJsonObject&,QWidget*parent=nullptr);
void showKimiCapsuleReceipt(const QJsonObject&,QWidget*parent=nullptr);
void showKimiWrapperReceipt(const QJsonObject&,QWidget*parent=nullptr);
void showKimiLatentResults(const QJsonObject&,QWidget*parent=nullptr);
void showKimiBlockLab(const KimiRegion&,QWidget*parent=nullptr);
void showKimiPreflight(const CatalogData&,const KimiMetadata&,int layer,int expert,QWidget*parent=nullptr);
void showLinkedAtlas(const Model&,int initial,AtlasCamera,int separation,QWidget*parent=nullptr);
void showCatalog(const CatalogData&,QWidget*parent=nullptr);
void showInterchangeReceipt(const QJsonObject&,QWidget*parent=nullptr);
void showOlmoeCoverage(const QJsonObject&,std::function<void(const QString&)>focus={},QWidget*parent=nullptr);
void showExpertOrbit(const QJsonObject&,std::function<void(const QString&)> focus={},QWidget*parent=nullptr);
void showTokenRouteField(const QJsonObject&,QWidget*parent=nullptr);
void showRouterBiasStudy(const QJsonObject&,QWidget*parent=nullptr);
void showForeignCohort(const QJsonObject&,QWidget*parent=nullptr);
void showRouterPolicyCohort(const QJsonObject&,QWidget*parent=nullptr);
void showRouterFactorial(const QJsonObject&,QWidget*parent=nullptr);
void showForeignTrial(const QJsonObject&,QWidget*parent=nullptr);
void showTokenContrast(const QJsonObject&,QWidget*parent=nullptr);
void showTokenScore(const QJsonObject&,QWidget*parent=nullptr);
void showCausalReplay(const QJsonObject&,QWidget*parent=nullptr);
void showExactFoldAssessment(const QJsonObject&,QWidget*parent=nullptr);
int showCoordinateProjection(const QJsonObject&,QWidget*parent=nullptr,bool allowWrite=false);
void showWidthStudy(const QJsonObject&,QWidget*parent=nullptr);
void showQuantLens(const QuantSnapshot&,QWidget*parent=nullptr);
void showRoutedStudy(const QJsonObject&,QWidget*parent=nullptr);
void showProbeResults(const QJsonObject&,QWidget*parent=nullptr);
class MainWindow final:public QMainWindow {
public:
    explicit MainWindow(QWidget*parent=nullptr);
    ~MainWindow() override;
    void openModelAsync(const QString&,std::function<void(bool)> done={});
    void openBindingAsync(const QString& path,bool dialog=true,std::function<void(bool)> done={});
    void saveArchiveAsync(const QString& path,int slot,bool dialog=true,std::function<void(bool)> done={});
    void verifySelectedSample();
    bool inspectorNoOverlap()const;
    bool openModel(const QString &path,bool dialog=true);
    bool openBinding(const QString &path,bool dialog=true);
    bool saveArchive(const QString& path,int slot,bool dialog=true);
    void setMode(ViewMode mode);
    void selectLayer(int layer);
    void selectTensor(int index);
    void selectPage(int delta);
    const Model* model()const{return model_.get();}
    int selectedLayer()const{return selectedLayer_;}
    int selectedTensor()const{return selectedTensor_;}
    AtlasViewport* viewport()const{return viewport_;}
    QTreeWidget* tree()const{return tree_;}
    QLineEdit* search()const{return search_;}
    QString lastError()const{return error_;}
    bool samplePending()const{return !sampleThreads_.isEmpty();}
    bool jobPending()const{return jobThread_!=nullptr;}
    void setFixtureBadge(bool value);
protected:
    void closeEvent(QCloseEvent*)override;
    void resizeEvent(QResizeEvent*)override;
private:
    void build();
    void setShortScreen(bool);
    void setNarrowLayout(bool);
    void showNarrowSide(bool inspector);
    bool narrow_=false,inspectSide_=false;
    QWidget *explorerPanel_=nullptr,*inspectorPanel_=nullptr,*paneSwitch_=nullptr,*regularHero_=nullptr;
    QPushButton *chooseExplore_=nullptr,*chooseInspect_=nullptr;
    QList<int> wideSplitSizes_;
    int savedWideWidth_=0;bool restoringWide_=false;
    void rememberWideSplit();
    void setCanvasFocus(bool);
    void refreshCanvasDetail();
    bool canvasFocus_=false;
    QPushButton *canvasFocusButton_=nullptr,*focusFrame_=nullptr,*focusInspect_=nullptr,*focusActions_=nullptr;
    QWidget*focusStrip_=nullptr,*topChrome_=nullptr,*commandChrome_=nullptr;
    QLabel*atlasHeading_=nullptr;
    QLabel *focusTitle_=nullptr,*focusReadout_=nullptr;
    QString focusSample_;
    bool eventFilter(QObject*,QEvent*)override;
    bool shortScreen_=false;
    QVector<QWidget*> secondaryLabels_;
    QLayout* bodyLayout_=nullptr;
    QLayout* headerLayout_=nullptr;
    QLayout* controlsLayout_=nullptr;
    QLayout* atlasLayout_=nullptr;
    void installModel(std::unique_ptr<Model>);
    void showSample(const Sample&);
    void invalidateSample(const QString&);
    void cancelSample();
    void startSampleWorker(int tensorIndex);
    void waitForSampleWorkers();
    void runJob(const QString&,std::function<void(const Progress&)>,std::function<void(const QString&)>);
    QThread*jobThread_=nullptr;
    std::shared_ptr<std::atomic_bool> jobCancel_;
    quint64 sampleGeneration_=0;
    std::shared_ptr<std::atomic_bool> sampleCancel_;
    QVector<QThread*> sampleThreads_;
    QWidget*inspectorContent_=nullptr;
    QPushButton*verifySampleButton_=nullptr;
    void treeRebuild();
    void populateHierarchy(int layer,int page);
    void browseHierarchy(int delta);
    void updateHierarchyControls();
    QMap<int,QVector<int>> hierarchyMatches_;
    QMap<int,QTreeWidgetItem*> hierarchyGroups_;
    QMap<int,int> hierarchyPages_;
    QWidget*hierarchyControls_=nullptr;
    QPushButton*hierarchyPrev_=nullptr,*hierarchyNext_=nullptr;
    QLabel*hierarchyRange_=nullptr;
    void renderDetails();
    void updateStatus();
    void chooseWorkspaceScope();void chooseIndexMode(const QString&);
    QPushButton*scopeButton_=nullptr;
    QStackedWidget*workspacePages_=nullptr;
    QLabel*workspaceHeading_=nullptr;
    QLabel*brandName_=nullptr;
    void refreshHeaderLabels();
    QWidget* makeWelcome();
    void chooseCatalog();
    void chooseKimiLatent();
    void chooseKimiCapsuleExport();
    void chooseKimiCapsuleInspect();
    void chooseKimiCapsuleReplay();
    void chooseKimiCapsuleProbe();
    void chooseKimiResidualProbe();
    void chooseKimiBudget();
    void chooseQwenSource();
    void chooseQwenProbe();
    void chooseKimiQwenBudget();
    void chooseKimiLocalFold();
    void chooseKimiMixtureExport();
    void chooseKimiMixtureInspect();
    void chooseKimiMixtureReplay();
    void chooseKimiMixtureProbe();
    void chooseKimiWrapperExport();
    void chooseKimiWrapperInspect();
    void chooseKimiWrapperReplay();
    void chooseKimiWrapperProbe();
    void chooseAction();
    void chooseTensorFocus();
    QPushButton* focusTensor_=nullptr;
    void editBinaryPage(std::shared_ptr<const Model>,int layer,int tensor,const BinaryPage&draft);
    void chooseFile();
    void chooseBinding();
    void chooseExport();
    void chooseTransfer();
    void chooseReindex(bool routerOnly=false);
    QPushButton*redirect_=nullptr;
    void chooseCoordinateProjection();void replayDerived();void probeDerived();void showDerivedReceipt(const QJsonObject&,const QString&);void chooseGranitePreset();void chooseOlmoeExport();void chooseOlmoeCoverage();
    void chooseProbe();
    void chooseExpertOrbit();
    QPushButton*expertOrbit_=nullptr;
    void chooseWidthStudy();
    void chooseExactFold();
    QPushButton*widthStudy_=nullptr;
    void chooseRoutedStudy();
    void chooseCausalReplay();
    void chooseTokenScore();
    void chooseRouterFactorial();
    void chooseRouterPolicyCohort();void chooseTokenContrast();void chooseForeignTrial();
    void chooseKimiWrapperReceiver();
    void chooseKimiWrapperFactorial();void chooseForeignCohort();
    void chooseRouterBias();
    QPushButton*tokenScore_=nullptr;
    QPushButton*causalReplay_=nullptr;
    void chooseQuantLens();
    QPushButton*quantLens_=nullptr;
    void chooseInterchange();
    QPushButton*probe_=nullptr,*interchange_=nullptr;
    void chooseMaterialization();
    QPushButton*materialize_=nullptr,*routedStudy_=nullptr;
    QPushButton*olmoeCoverage_=nullptr,*olmoeExport_=nullptr,*granitePreset_=nullptr;
    QPushButton*routerButton_=nullptr;
    QPushButton* transferButton_=nullptr;
    void fail(const QString&,bool);
    void annotateSelection();
    void updatePageControls();
    std::unique_ptr<Model> model_;
    std::unique_ptr<Binding> binding_;
    int selectedLayer_=-2,selectedTensor_=-1;
    bool rebuilding_=false,fixture_=false;
    QString error_;
    QLabel *subtitle_,*modelName_,*sourceBadge_,*metrics_,*viewCaption_,*treeCount_,*inspectorTitle_,*inspectorInfo_,*sampleText_,*footer_,*bindingText_,*fileState_,*selectionTag_;
    QPushButton *bindButton_,*exportButton_,*stack_,*explode_,*layerButton_,*prevPage_,*nextPage_;
    QLabel* pageIndicator_=nullptr;
    QWidget*spreadControls_=nullptr;
    QLineEdit* search_;
    QTreeWidget*tree_;
    AtlasViewport*viewport_;
    Heatmap*heatmap_;
    QTableWidget*properties_;
    QListWidget*rawValues_;
};
void installTheme(QApplication&);
void showObservedRoutes(const EvidenceReport&,QWidget*parent=nullptr);
void showEvidenceDialog(const EvidenceReport&,QWidget*parent=nullptr);
}

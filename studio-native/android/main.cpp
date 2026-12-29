#include "../src/studio.hpp"
#include <QApplication>
#include <QDir>
#include <QJniObject>
#include <QTimer>
#include <QStandardPaths>

int main(int argc, char **argv) {
    // Studio uses its existing narrow landscape layout. All files are local
    // working copies selected from the Android launcher through SAF.
    qputenv("QT_SCALE_FACTOR", "0.65");
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    QApplication app(argc, argv);
    QCoreApplication::setApplicationName("WeightLab Studio");
    wl::installTheme(app);
    const QJniObject activity = QNativeInterface::QAndroidApplication::context();
    const auto intent = activity.callObjectMethod("getIntent", "()Landroid/content/Intent;");
    const auto path = intent.callObjectMethod("getStringExtra", "(Ljava/lang/String;)Ljava/lang/String;",
                                             QJniObject::fromString("checkpoint").object()).toString();
    QDir::setCurrent(path.isEmpty() ? QStandardPaths::writableLocation(QStandardPaths::AppDataLocation)
                                    : QFileInfo(path).absolutePath());
    wl::MainWindow window;
    window.showMaximized();
    if (!path.isEmpty()) {
        QTimer::singleShot(0, &window, [&window, path] { window.openModelAsync(path); });
    }
    return app.exec();
}

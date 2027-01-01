#pragma once

#include <QComboBox>
#include <QCoreApplication>
#include <QJsonObject>
#include <QLabel>
#include <QSignalBlocker>
#include <QTranslator>

namespace zsplat::viewer {

class Language final : public QObject {
    Q_OBJECT
public:
    static Language& instance();
    QJsonObject set(const QString& language);
    QJsonObject state() const;

signals:
    void changed();

private:
    Language();
    QTranslator* catalog_;
    QTranslator qt_;
    QString preference_;
    QString effective_;
};

inline QString ui_text(const char* source) {
    return QCoreApplication::translate("Viewer", source);
}

// Bind only UI strings, never user data such as camera names or paths.
template<class Update>
void bind_ui(QObject* owner, Update update) {
    QObject::connect(&Language::instance(), &Language::changed, owner, update);
    update();
}

template<class Control>
Control* ui_caption(Control* control, const char* source) {
    bind_ui(control, [control, source] { control->setText(ui_text(source)); });
    return control;
}

inline QLabel* ui_label(const char* source) {
    return ui_caption(new QLabel, source);
}

inline void ui_item(QComboBox* box,
                    const char* source,
                    const QVariant& value = {}) {
    const int index = box->count();
    box->addItem(QString(), value);
    bind_ui(box, [box, index, source] {
        const QSignalBlocker block(box);
        box->setItemText(index, ui_text(source));
    });
}

inline void ui_tip(QWidget* widget, const char* source) {
    bind_ui(widget, [widget, source] { widget->setToolTip(ui_text(source)); });
}

inline QString ui_error(const QString& error) {
    return ui_text("Error: %1").arg(ui_text(error.toUtf8().constData()));
}

}  // namespace zsplat::viewer

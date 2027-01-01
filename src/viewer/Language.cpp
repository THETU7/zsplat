#include "Language.h"

#include <QFile>
#include <QLibraryInfo>
#include <QLocale>
#include <QSettings>
#include <QXmlStreamReader>
#include <stdexcept>

namespace zsplat::viewer {
namespace {
#ifndef ZSPLAT_VIEWER_QM
// Minimal Qt installations may have Widgets without Linguist Tools. The
// viewer uses one context, with no disambiguation or numerus entries.
class TsCatalog final : public QTranslator {
public:
    explicit TsCatalog(QObject* parent) : QTranslator(parent) {
        QFile file(":/translations/zh_CN.ts");
        if (!file.open(QIODevice::ReadOnly)) return;
        QXmlStreamReader xml(&file);
        QString source;
        while (!xml.atEnd()) {
            if (xml.readNext() != QXmlStreamReader::StartElement) continue;
            if (xml.name() == u"source")
                source = xml.readElementText();
            else if (xml.name() == u"translation" &&
                     !xml.attributes().hasAttribute("type"))
                messages_.insert(source, xml.readElementText());
        }
        if (xml.hasError()) messages_.clear();
    }
    bool isEmpty() const override { return messages_.isEmpty(); }
    QString translate(const char* context,
                      const char* source,
                      const char*,
                      int) const override {
        return qstrcmp(context, "Viewer") == 0
                   ? messages_.value(QString::fromUtf8(source))
                   : QString();
    }

private:
    QHash<QString, QString> messages_;
};
#endif

bool supported(const QString& language) {
    return language == "system" || language == "en" || language == "zh_CN";
}
}  // namespace

Language& Language::instance() {
    static auto* language = new Language;
    return *language;
}

Language::Language() : QObject(QCoreApplication::instance()) {
#ifdef ZSPLAT_VIEWER_QM
    catalog_ = new QTranslator(this);
    if (!catalog_->load(":/translations/zh_CN.qm"))
        qWarning("Could not load viewer translations");
#else
    catalog_ = new TsCatalog(this);
#endif
    const auto saved =
        QSettings("zsplat", "viewer").value("language").toString();
    set(supported(saved) ? saved : "system");
}

QJsonObject Language::set(const QString& language) {
    if (!supported(language))
        throw std::invalid_argument("Unsupported language");
    const bool chinese = language == "zh_CN" ||
                         (language == "system" &&
                          QLocale::system().language() == QLocale::Chinese);
    const QString effective = chinese ? "zh_CN" : "en";
    if (effective != effective_) {
        if (chinese) {
            if (qt_.load("qtbase_zh_CN",
                         QLibraryInfo::path(QLibraryInfo::TranslationsPath)))
                QCoreApplication::installTranslator(&qt_);
            QCoreApplication::installTranslator(catalog_);
        } else if (!effective_.isEmpty()) {
            QCoreApplication::removeTranslator(catalog_);
            QCoreApplication::removeTranslator(&qt_);
        }
        effective_ = effective;
    }
    if (preference_ != language) {
        if (!preference_.isEmpty())
            QSettings("zsplat", "viewer").setValue("language", language);
        preference_ = language;
        emit changed();
    }
    return state();
}

QJsonObject Language::state() const {
    return {{"language", preference_}, {"effective_language", effective_}};
}
}  // namespace zsplat::viewer

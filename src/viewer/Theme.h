#pragma once

#include <QApplication>
#include <QPalette>

namespace zsplat::viewer {

inline void apply_theme(QApplication& app) {
    app.setStyle("Fusion");
    QPalette palette;
    palette.setColor(QPalette::Window, "#24262e");
    palette.setColor(QPalette::WindowText, "#dce0ea");
    palette.setColor(QPalette::Button, "#333845");
    palette.setColor(QPalette::ButtonText, "#e6e8ed");
    palette.setColor(QPalette::Base, "#191c22");
    palette.setColor(QPalette::AlternateBase, "#292d36");
    palette.setColor(QPalette::Text, "#e6e8ed");
    palette.setColor(QPalette::Highlight, "#346ba8");
    palette.setColor(QPalette::HighlightedText, Qt::white);
    palette.setColor(QPalette::ToolTipBase, "#191c22");
    palette.setColor(QPalette::ToolTipText, "#e6e8ed");
    for (auto role :
         {QPalette::Text, QPalette::WindowText, QPalette::ButtonText})
        palette.setColor(QPalette::Disabled, role, "#838b9b");
    app.setPalette(palette);
    app.setStyleSheet(R"(
        QWidget { font-size: 13px; }
        QWidget#welcome { background: #191c22; }
        QLabel#brand { font-size: 32px; font-weight: 700; color: #edf3ff; }
        QLabel#hint { color: #a4b1c5; }
        QPushButton#recent { text-align: left; padding: 7px 12px; background: #242932; }
        QPushButton#recent:hover { background: #303c51; }
        QPushButton:flat { color: #8bbfff; background: transparent; }
        QLabel#stats { color: #95c4fc; }
        QMainWindow, QStatusBar, QMenuBar { background: #171a1f; }
        QMenuBar::item { padding: 6px 11px; }
        QMenuBar::item:selected, QToolButton:hover, QPushButton:hover { background: #3b4251; }
        QToolBar { background: #24262e; border: none; padding: 4px; spacing: 5px; }
        QToolBar::separator { width: 1px; background: #404551; margin: 4px; }
        QToolButton, QPushButton { border-radius: 4px; padding: 5px 9px; }
        QPushButton { background: #353b48; }
        QToolButton:checked { color: #91c4ff; background: #293e59; }
        QPushButton#section { text-align: left; font-weight: 600; background: #2d313c; padding: 4px 10px; }
        QPushButton#section:hover { background: #373d4c; }
        QPushButton#start, QPushButton#stop { font-weight: 600; padding: 8px; background: #59a3ff; color: #101d2d; }
        QPushButton#start:hover { background: #80b9ff; }
        QPushButton#start:disabled { background: #314762; color: #a4bad5; }
        QPushButton#stop { background: #eb767c; }
        QPushButton#stop:disabled { background: #6b4048; color: #d6b1b1; }
        QLineEdit, QComboBox, QAbstractSpinBox { background: #191c22; border: 1px solid #393e4a; border-radius: 4px; padding: 2px 6px; }
        QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus { border-color: #59a3ff; }
        QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled { background: #22252c; }
        QComboBox::drop-down { border: none; width: 21px; }
        QComboBox::down-arrow, QAbstractSpinBox::down-arrow { image: url(:/icons/down.svg); width: 14px; height: 14px; }
        QAbstractSpinBox::up-arrow { image: url(:/icons/up.svg); width: 14px; height: 14px; }
        QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { border: none; width: 18px; }
        QMainWindow::separator { background: #14161b; width: 4px; }
        QMainWindow::separator:hover { background: #59a3ff; }
        QStatusBar::item, QScrollArea { border: none; }
        QStatusBar QLabel { color: #adb7c9; padding: 4px 10px; }
        QLabel#title { background: #20232b; color: #83bcff; font-weight: bold; padding: 10px 14px; border-bottom: 2px solid #427ec5; }
        QSplitter::handle { background: #171a1f; height: 4px; }
        QTreeWidget { background: #20232b; border: none; outline: none; }
        QTreeWidget::item { height: 24px; padding: 0 3px; }
        QTreeWidget::item:selected { background: #314762; color: #cfe4ff; }
        QTreeWidget::item:hover { background: #343d4d; }
        QTabWidget::pane { border: none; }
        QTabBar::tab { padding: 8px 18px; background: #20232b; color: #a6afc1; border-bottom: 2px solid #20232b; }
        QTabBar::tab:selected { color: #83bcff; border-bottom-color: #59a3ff; }
        QLabel#group { background: #2d313c; font-weight: 600; padding: 6px 10px; }
        QLabel#metric { color: #8fc1ff; font-weight: 600; }
        QProgressBar { background: #353b48; border-radius: 3px; }
        QProgressBar::chunk { background: #59a3ff; border-radius: 3px; }
        QScrollBar:vertical { background: transparent; width: 7px; }
        QScrollBar::handle:vertical { background: #525b6c; min-height: 24px; border-radius: 3px; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
    )");
}
}  // namespace zsplat::viewer

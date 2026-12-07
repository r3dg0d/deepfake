import QtQuick
import QtQuick.Controls

Button {
    id: root
    property string iiSlot: ""
    property string irisSlot: ""
    property var targetScreen
    objectName: "deepfakeOpenIntegrity"
    text: qsTr("Export integrity")
    Accessible.description: qsTr("Open an optional text-only local export integrity check.")
    implicitWidth: Math.max(172, implicitContentWidth + 26)
    implicitHeight: 38
    onClicked: IntegrityState.open()
    background: Rectangle {
        radius: height / 2
        color: root.palette.button
        border.color: Qt.alpha(root.palette.highlight, root.visualFocus ? 1 : 0.45)
        border.width: root.visualFocus ? 2 : 1
    }
    contentItem: Text {
        text: root.text
        textFormat: Text.PlainText
        color: root.palette.buttonText
        font: root.font
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}

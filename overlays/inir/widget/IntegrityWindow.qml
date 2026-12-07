pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: root
    title: qsTr("Synthetic export integrity")
    width: 465
    height: 480
    visible: IntegrityState.shown
    onClosing: IntegrityState.close()
    onVisibleChanged: {
        if (!visible) {
            source.clear();
            pin.clear();
            permission.checked = false;
        }
    }
    Shortcut {
        sequence: "Escape"
        context: Qt.WindowShortcut
        onActivated: IntegrityState.close()
    }

    ScrollView {
        id: scroll
        anchors.fill: parent
        contentWidth: availableWidth
        padding: 14
        ColumnLayout {
            width: scroll.availableWidth
            spacing: 10
            Label {
                Layout.fillWidth: true
                text: qsTr("Read-only check for a previously exported, authorized synthetic MP4. A match does not establish consent, origin, a signature, or visible disclosure.")
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
            }
            TextField {
                id: source
                objectName: "deepfakeIntegrityPath"
                Layout.fillWidth: true
                placeholderText: qsTr("Paste the local absolute MP4 path")
                Accessible.name: qsTr("Authorized local MP4 path (hidden)")
                echoMode: TextInput.Password
                maximumLength: 4096
                onTextChanged: IntegrityState.invalidate()
                enabled: !IntegrityState.busy
            }
            TextField {
                id: pin
                objectName: "deepfakeIntegrityPin"
                Layout.fillWidth: true
                placeholderText: qsTr("Paste the independently saved SHA-256")
                Accessible.name: qsTr("Previously saved SHA-256 (hidden)")
                echoMode: TextInput.Password
                maximumLength: 64
                onTextChanged: IntegrityState.invalidate()
                enabled: !IntegrityState.busy
            }
            CheckBox {
                id: permission
                objectName: "deepfakeIntegrityPermission"
                Layout.fillWidth: true
                text: qsTr("I have permission to check this synthetic export.")
                onCheckedChanged: IntegrityState.invalidate()
                enabled: !IntegrityState.busy
            }
            RowLayout {
                Layout.fillWidth: true
                Button {
                    objectName: "deepfakeIntegrityVerify"
                    text: IntegrityState.busy ? qsTr("Checking…") : qsTr("Verify export")
                    Accessible.description: qsTr("Checks the explicit file against its unsigned record and the previously saved checksum.")
                    enabled: !IntegrityState.busy && IntegrityState.valid(source.text, pin.text, permission.checked)
                    onClicked: IntegrityState.verify(source.text, pin.text, permission.checked)
                }
                Button {
                    objectName: "deepfakeIntegrityClose"
                    text: qsTr("Close")
                    Accessible.description: qsTr("Close and clear this check.")
                    onClicked: IntegrityState.close()
                }
            }
            Label {
                objectName: "deepfakeIntegrityResult"
                Layout.fillWidth: true
                text: IntegrityState.status
                visible: text.length > 0
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
            }
        }
    }
}

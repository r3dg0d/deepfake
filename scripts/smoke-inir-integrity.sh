#!/usr/bin/env bash
# Verify packaged widgets and CLI against a previously authorized synthetic file.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
pkg=$(realpath "${1:?Nix package containing the integrity widget is required}")
synthetic=$(realpath "${2:?Provide only an existing authorized synthetic MP4 fixture}")
[[ "$pkg" == /nix/store/* && -x "$pkg/bin/deepfake" && -f "$synthetic" ]]
share="$pkg/share/deepfake/widgets/deepfake-export-integrity"
[[ -f "$share/widget.json" ]]
for file in overlays/inir/widget/*; do cmp "$file" "$share/${file##*/}"; done
weston=${WESTON_BIN:-weston}
niri=${NIRI_BIN:-niri}
qs=${QUICKSHELL_BIN:-quickshell}
[[ "${MESA_EGL_JSON:-}" == /nix/store/* && -f "$MESA_EGL_JSON" ]]
tool_path=
for name in bash sh cat cp cmp grep mkdir chmod readlink sha256sum sleep stat strace timeout wc wtype "$weston" "$niri" "$qs"; do
    path=$(command -v "$name")
    exe=$(readlink -f "$path")
    [[ "$exe" == /nix/store/* ]]
    tool_path+=":${path%/*}:${exe%/*}"
done
shell=$(readlink -f "$(command -v bash)")
host_net=$(readlink /proc/self/ns/net)
host_ipc=$(readlink /proc/self/ns/ipc)
[[ -n "$host_net" && -n "$host_ipc" ]]
root=$(mktemp -d)
trap 'chmod -R u+w "$root"; rm -rf -- "$root"' EXIT
cp -R "$share" "$root/widget"
cp overlays/inir/smoke.qml "$root/smoke.qml"
printf '#!%s\nexec %s /private/wrapper.bash "$@"\n' "$shell" "$shell" >"$root/verifier"
chmod 700 "$root/verifier"
cat >"$root/wrapper.bash" <<'WRAPPER'
set -euo pipefail
[[ "$#" == 5 && "$1" == verify-export && "$2" == --expect-sha256 && "$4" == -- ]]
[[ "$3" =~ ^[a-f0-9]{64}$ && "$5" == /private/*.mp4 ]]
printf '%s\n' 'pinned verify-export' >> /private/verifier-calls
if [[ "$INTEGRITY_CASE" == invalid-report ]]; then
    printf '%s\n' '{"matches":true,"verification":"local bytes only; unsigned record","filename":"DO NOT DISPLAY"}'
    exit 0
fi
status=0
strace -qq -f -e trace=socket,connect,sendto,sendmsg,sendmmsg -o /private/verifier.trace \
    "$REAL_CLI" "$@" 2>/private/cli-stderr.log || status=$?
printf '%s\n' "$status" >> /private/cli-exit.log
# glibc may probe the absent NSS daemon in this jail. Any actual connect,
# another endpoint, or packet send is rejected.
if grep -Ev '^[0-9]+ +socket\(AF_UNIX, SOCK_STREAM\|SOCK_CLOEXEC\|SOCK_NONBLOCK, 0\) += [0-9]+$|^[0-9]+ +connect\([0-9]+, \{sa_family=AF_UNIX, sun_path="/var/run/nscd/socket"\}, [0-9]+\) += -1 ENOENT \(No such file or directory\)$' /private/verifier.trace >> /private/net-violations.log; then
    exit 97
fi
exit "$status"
WRAPPER
cat >"$root/stage.bash" <<'STAGE'
set -euo pipefail
cd /private
umask 077
net=$(readlink /proc/self/ns/net)
ipc=$(readlink /proc/self/ns/ipc)
[[ -n "$net" && -n "$ipc" && "$net" != "$HOST_NET" && "$ipc" != "$HOST_IPC" ]]
for absent in /run/user /run/dbus /dev/dri /dev/input /dev/snd /dev/video0 /var/run/nscd/socket; do test ! -e "$absent"; done
[[ $(wc -l </proc/net/route) == 1 ]]
mkdir -p home runtime config cache state data
chmod 700 runtime
export HOME=/private/home XDG_RUNTIME_DIR=/private/runtime XDG_CONFIG_HOME=/private/config
export XDG_CACHE_HOME=/private/cache XDG_STATE_HOME=/private/state XDG_DATA_HOME=/private/data
export XDG_CONFIG_DIRS=/private/config XDG_DATA_DIRS=/private/data
export DBUS_SESSION_BUS_ADDRESS=unix:path=/private/runtime/no-session-bus
export DBUS_SYSTEM_BUS_ADDRESS=unix:path=/private/runtime/no-system-bus
export LIBGL_ALWAYS_SOFTWARE=1 QT_QUICK_BACKEND=software QT_QPA_PLATFORM=wayland CUDA_VISIBLE_DEVICES=
export LANG=C.UTF-8 LC_ALL=C.UTF-8
printf '%s\n' 'PASS sealed network, IPC, filesystem/config/runtime and absent hardware before launch'

# Save a preexisting fixture's expected digest independently, before writing the modeled receipt.
cp /trusted-synthetic.mp4 synthetic-copy.mp4
pin_read=$(sha256sum synthetic-copy.mp4)
export TRUSTED_FIXTURE_PIN=${pin_read%% *}
size=$(stat -c %s synthetic-copy.mp4)
printf '{"schema":1,"sha256":"%s","bytes":%s,"disclosure":"synthetic-media-watermark-enabled-at-export"}\n' \
    "$TRUSTED_FIXTURE_PIN" "$size" > synthetic-copy.mp4.provenance.json
original=$(sha256sum synthetic-copy.mp4 synthetic-copy.mp4.provenance.json)

weston_pid= niri_pid=
cleanup() {
    for pid in "$niri_pid" "$weston_pid"; do
        [[ -z "$pid" ]] || kill "$pid" 2>/dev/null || :
    done
    wait 2>/dev/null || :
}
trap cleanup EXIT
wait_until() {
    for _ in {1..80}; do
        if "$@"; then return; fi
        sleep .08
    done
    printf 'Timed out waiting for %s\n' "$*" >&2
    return 1
}
find_socket() {
    for path in "$XDG_RUNTIME_DIR"/niri.wayland-*."$niri_pid".sock; do
        if [[ -S "$path" ]]; then printf '%s\n' "$path"; return; fi
    done
    return 1
}
"$WESTON" --backend=headless --renderer=pixman --no-config --idle-time=0 \
    --socket=integrity-weston --width=1000 --height=720 >weston.log 2>&1 &
weston_pid=$!
wait_until test -S "$XDG_RUNTIME_DIR/integrity-weston"
printf 'prefer-no-csd\n' > niri.kdl
WAYLAND_DISPLAY=integrity-weston RUST_LOG=niri=info "$NIRI" -c /private/niri.kdl >niri.log 2>&1 &
niri_pid=$!
wait_until find_socket >/dev/null
export NIRI_SOCKET=$(find_socket)
display0=${NIRI_SOCKET##*/niri.}
export WAYLAND_DISPLAY=${display0%%.*}
test -S "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY"

for case in match mismatch missing-file invalid-report missing-cli; do
    export INTEGRITY_CASE="$case" DEEPFAKE_INIR_BIN=/private/verifier
    if [[ "$case" == missing-cli ]]; then export DEEPFAKE_INIR_BIN=/private/missing-cli; fi
    : > verifier-calls
    if ! timeout 13s "$QS" --no-color --path /private/smoke.qml > "$case.log" 2>&1; then
        printf '%s calls recorded before failure\n' "$(wc -l < verifier-calls)" >&2
        exit 1
    fi
    grep -F 'PASS packaged native integrity widget:' "$case.log"
    if [[ "$case" == missing-cli ]]; then
        [[ ! -s verifier-calls ]]
    else
        [[ $(wc -l < verifier-calls) == 1 ]]
    fi
    if grep -F 'synthetic-copy.mp4' "$case.log" || grep -F "$TRUSTED_FIXTURE_PIN" "$case.log"; then
        printf '%s\n' 'Input leaked into Quickshell log' >&2
        exit 1
    fi
done
[[ "$original" == "$(sha256sum synthetic-copy.mp4 synthetic-copy.mp4.provenance.json)" ]]
test ! -s /private/net-violations.log
test ! -e "$XDG_CONFIG_HOME/deepfake"
test ! -e "$XDG_STATE_HOME/deepfake"
printf '%s\n' 'PASS only explicit pinned checks; no successful CLI connection, data mutation or input disclosure to Quickshell logs'
STAGE
if ! timeout --kill-after=5s 65s bwrap --unshare-all --new-session --die-with-parent --clearenv \
    --ro-bind /nix/store /nix/store --ro-bind "$synthetic" /trusted-synthetic.mp4 \
    --proc /proc --dev /dev --tmpfs /run --tmpfs /tmp --bind "$root" /private \
    --setenv HOST_NET "$host_net" --setenv HOST_IPC "$host_ipc" --setenv PATH "${tool_path#:}" \
    --setenv WESTON "$(readlink -f "$(command -v "$weston")")" \
    --setenv NIRI "$(readlink -f "$(command -v "$niri")")" \
    --setenv QS "$(readlink -f "$(command -v "$qs")")" --setenv REAL_CLI "$pkg/bin/deepfake" \
    --setenv __EGL_VENDOR_LIBRARY_FILENAMES "$MESA_EGL_JSON" \
    -- "$shell" /private/stage.bash; then
    for log in "$root"/*.log; do
        [[ ! -f "$log" ]] || { printf '\n--- %s ---\n' "${log##*/}"; tail -18 "$log"; }
    done >&2
    exit 1
fi

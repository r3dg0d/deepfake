# Private input comes from the widget's stdin, not from Quickshell's argv logs.
set -eu
IFS= read -r export_path
IFS= read -r independent_pin
cli=${DEEPFAKE_INIR_BIN:-deepfake}
command -v "$cli" >/dev/null 2>&1 || exit 127
case "$export_path" in /*.[Mm][Pp]4) ;; *) exit 2 ;; esac
case "$independent_pin" in ''|*[!0-9a-f]*) exit 2 ;; esac
[ "${#independent_pin}" -eq 64 ] || exit 2
exec "$cli" verify-export --expect-sha256 "$independent_pin" -- "$export_path"

# Optional native iNiR export integrity widget

Copy the contents of `overlays/inir/widget/` from this checkout or the
Nix package's `share/deepfake/widgets/deepfake-export-integrity/` directory
to `${XDG_CONFIG_HOME:-$HOME/.config}/inir/widgets/deepfake-export-integrity/`.
Make this build of `deepfake` available to iNiR on PATH. Choose **Export
integrity** in the custom widget picker. No widget or service is activated
by the package. Remove the copied directory to roll back. The standalone
Quickshell session status card is separate and unchanged.

Opening the face never starts a check. Paste only an authorized,
previously exported **synthetic MP4**'s absolute local path and a 64-digit
SHA-256 you independently saved before verification. Do not obtain the pin
from the receipt that you are checking. Confirm permission, then press
**Verify export**. The face does not browse files, show names or pictures,
open a player, capture anything, edit files, or generate media. Inputs
are masked and results expire when an input changes or the window closes.
No checks run automatically.

The check reads just the specified file and its expected adjacent unsigned
record, does not decode it, and reports only status. A match does not attest
consent, origin, a signature or visible watermark. The installer and widget
cannot verify that an operator's authorization assertion is true. The
widget does not store paths or pins; another same-user process may still
be able to inspect the invocation of the backend CLI during a check.
Large files may exceed the widget's ten-second deadline.

For a trial, use only a generated synthetic bundle and a digest you saved independently.

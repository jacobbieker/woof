# PPR add-on: terms and provenance

`woof_ppr/remap.cu` is a **modified version of PPR**, Darren Engwirda's
piecewise polynomial reconstruction library (<https://github.com/dengwirda/PPR>,
commit `3c2246463d5de14f492139987bd84978b84e86ea`, the one E3SM v3.2.0 pins).
It is not PPR as its author distributes it. `LICENSE` is PPR's `LICENSE.md`,
unchanged.

Under that licence:

- The code here and the modifications to it remain under the copyright of
  PPR's author. The whole header stays in each file.
- Private, research and institutional use is free.
- No compensation may be received through use of the software. Source and
  object code must be available without charge.
- Distribution as part of a commercial system is allowed **only by direct
  arrangement with PPR's author**.

What was changed, and when, is at the top of `woof_ppr/remap.cu` and
`woof_ppr/__init__.py`. `oracle/` holds no PPR source: it checks a PPR
checkout against `SOURCES.sha256` and compiles it unchanged.

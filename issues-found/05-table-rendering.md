# Table renderer requires string cells

**What:** The first transition-table rendering failed because integer cells were passed to the shared HTML renderer.

**Evidence:** `paired-error-audit/render.py` originally supplied counts as integers; the renderer's regular-expression formatter raised `TypeError`.

**Impact:** No scientific result changed. The accuracy table rendered; the transition table was initially absent.

**Fix/status:** Convert counts to strings at presentation time. Both PNGs rendered successfully and were visually checked for clipping, labels and numerical agreement with saved JSON.

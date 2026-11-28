# Figure QA record, nature_v1

Redrawn 2026-11-27 with a Python matplotlib backend. All numeric values
are unchanged from v2; only composition, palette and typography changed.

## Geometry and typography
- Canvas: 183 mm double-column width, heights 58-76 mm; single-panel Fig. 3 at 183 mm.
- Type: Arial, body and axis labels 7 pt, tick and annotation 6.5 pt, panel letters 8 pt bold.
- Panel letters placed by fixed physical offset (-13.5 pt x, +2.5 pt y); no in-panel titles.
- Editable text: pdf.fonttype 42, svg.fonttype none. Exports: pdf, svg, png 600 dpi, tiff 600 dpi LZW.
- Palette: Grad-CAM teal #42949E, occlusion blue #3775BA, integrated gradients red #B64342,
  neutral grey #CFCECE, ink #272727.

## Composition changes per figure
1. Fig. 1 - dumbbell panels, one row per cohort and protocol; Grad-CAM dot carries its value,
   random ordering is the open circle; legend moved above panel a and shared by both panels.
2. Fig. 2 - three equal panels; bars lose grid lines, point labels offset per position to clear
   the rising and falling segments.
3. Fig. 3 - nine cells sorted by backbone then family, hairline separators between backbones,
   value printed at the interval end, fold count in a right-hand column; in-panel backbone
   repeats removed.
4. Fig. 4 - shared x range, direct endpoint labels placed beside the last marker so they no
   longer cross the descending curve; three y ticks on the gap panel.
5. Fig. 5 - per-slide lines kept, mean values placed in the left margin, class-change note
   above the bars, delta printed under the matched bar, null band label inside the band.
6. Fig. 6 - forest panel plus per-fold strip; fold counts moved below the mean rule; y range
   widened so the polarity fold differences are not clipped.
7. Fig. 7 - risk-coverage curves separated by line style, y range trimmed to the data;
   AURC lollipop unchanged in values.

## Machine checks
- validate_figure.py --backend python: 21 pass, 0 warn, 0 fail.
- require_matplotlib_panel_alignment (strict, 1.5 pt): PASS for Figs. 1, 2, 4, 5, 6, 7;
  Fig. 3 single panel, not applicable. Reports in *.alignment.json and *.alignment.svg.
- audit_pdf_text.py --min-pt 5: PASS on all seven PDFs.
- audit_figure_collisions.py: PASS on all seven PDFs; one contained fill overlay in Fig. 5c
  (the null band beneath the point) reviewed at final size and intentional.

## Note on the review document
The manuscript embeds each figure at 6.7 in (170 mm) inside a 5.8 in text block, so the
typeset copy displays about 0.81 of the authored size (5.3-5.7 pt body). The standalone
files in this folder are the 183 mm versions intended for submission.

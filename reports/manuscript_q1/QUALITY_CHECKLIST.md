# Final quality checklist

Checked on 19 October 2026 after the Word and PDF files were regenerated.

| Check | Status |
| --- | --- |
| Word file opens and was exported by Microsoft Word | Yes. `MRI_to_Insight_Q1_manuscript.docx` |
| PDF exported from that Word file | Yes. `MRI_to_Insight_Q1_manuscript.pdf`, 20 pages |
| Eight figures embedded in the docx | Yes (`word/media`, 8 images) |
| Figures 1–8 and Tables 1–4 cited | Yes |
| Test accuracy 95.06%, macro-F1 0.9495, glioma recall 82.75%, confusion counts 331/37/31/1 | Match `extended_metrics.json` |
| Ablation 87.62% vs 71.00% kept separate from the full-training score | Yes |
| ROC legend rounding (1.000 vs 0.9996 / 0.9998) disclosed | Yes |
| Pre-continuation 94.94% / 0.9481 / 81.75% marked as not recomputed | Yes |
| Knowledge-base size 20 passages | Matches `kb_metadata.json` |
| Dataset 1,400 / 400 per class | Counted on the data directory named in the metric files |
| Class-index MSE/MAE/R² not used as results | Yes |
| No claim of clinical validation, device clearance, or superiority over BrAInVision or Nguezet et al. | Yes |
| Author identity, funding, ethics, and code URL left blank | Yes, on purpose |
| Figure 2 legend no longer drawn on top of the curves | Rechecked on the exported page |
| Equation text uses p(c) and mean/sd wording so subscripts are not corrupted | Yes |

Unresolved before submission:

1. Fill the declaration placeholders with true statements.
2. Record the exact Python, PyTorch, torchvision, and FAISS versions and the CPU used for the retained run if the journal requires them.
3. Do not describe the manuscript as ready for Medical Image Analysis or IEEE TMI. The audit lists the missing experiments.
4. The ROC figure is the original saved plot. Its legend rounds two areas; Table 2 is the authoritative four-decimal source.
5. Page count is 20 in Word’s statistics for this A4, Times New Roman, 12 pt file. A journal template will change pagination.

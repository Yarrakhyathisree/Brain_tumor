# Technical audit — MRI-to-Insight manuscript

This note records what was examined, which numbers were recomputed from saved files, which claims were not, and what still blocks a highly selective clinical-AI journal.

## Files examined

Word documents:

- `C:\Users\khyat\Downloads\brain_q1 (1).docx` (unique; long draft, about 266,000 characters of extracted text).
- `C:\Users\khyat\Downloads\paper.docx`, `paper (1).docx`, `paper (2).docx`, and `paper (3).docx`. These four files are byte-identical (MD5 `f4ecc62f5a621d2bc47af00d6359ba63`).

Code and configuration: `src/config.py`, `src/classifier/data.py`, `src/classifier/model.py`, `src/classifier/train.py`, `src/classifier/finetune_glioma.py`, `src/classifier/gradcam.py`, `src/rag/index.py`, `src/rag/retrieve.py`, `src/rag/chunking.py`, `src/llm/prompts.py`, `src/llm/report.py`, `src/ablation/retrieval.py`, `workingmodel_scores.py`.

Saved results: `reports/classifier/extended_metrics.json`, `test_metrics.json`, `train_history.json`, `finetune_glioma_history.json`, `reports/ablation/ablation_results.json`, `reports/rag/retrieval_validation.json`, `reports/workingmodel_scores/workingmodel_scores.json`, `models/vector_store/kb_metadata.json`, Grad-CAM samples under `reports/classifier/gradcam_samples/`, and `reports/llm/sample_report_groq.md`.

Images: the four supplied architecture/UI screenshots were reviewed. The manuscript uses redrawn charts and the original Grad-CAM overlays. Full Streamlit screenshots were not inserted, because they include interface chrome and an offline-fallback API-key message rather than a new measurement.

Dataset enumeration (the directory named in the metric files, `C:\Users\khyat\Desktop\cursor\brain_tumor\data`): Training 1,400 per class; Testing 400 per class. The class folders under this workspace’s `data/` directory were not the evaluated snapshot.

## Implementation that the manuscript follows

- Task: four-class JPEG slice classification. Labels and head order: glioma, meningioma, notumor, pituitary.
- Preprocessing: RGB, 224×224, ImageNet mean/std. Augmentation on the fitting loader only (rotation ±10°, translate 5%, brightness/contrast 0.1).
- Model: torchvision ResNet-18, ImageNet default weights, new 4-unit linear head. EfficientNet-B0 exists in code and was not the reported checkpoint.
- Optimization: AdamW, label smoothing 0.05, cosine annealing to 1e-6, batch 32, head warm-up of 2 epochs, early-stopping patience 4. Primary history: 8 epochs, best validation accuracy 0.9857 at epoch 7.
- Continuation: glioma weight ×2, label smoothing 0.02, learning rates ×0.25. Saved history has 4 epochs. Retained checkpoint metadata: epoch `ft-1`, validation accuracy 0.9892857.
- Grad-CAM: hooks on `layer4` final block, predicted class, ReLU, bilinear resize, overlay alpha 0.45. No mask metric.
- Retrieval: 20 passages (verified in `kb_metadata.json`), all-MiniLM-L6-v2, FAISS `IndexFlatIP`, top-k 4, class filter with fallback fill.
- Reports: Claude or Groq when a key exists; otherwise a template. The writer does not receive pixels.

## Results checked against saved JSON

Retained test checkpoint, N = 1,600:

- Accuracy 0.9506 (1,521/1,600). Macro-F1 0.9495. Macro precision 0.9535.
- Confusion matrix: glioma row 331, 37, 31, 1; meningioma 3, 392, 1, 4; no tumor 0, 0, 400, 0; pituitary 0, 2, 0, 398.
- One-vs-rest ROC-AUC: glioma 0.9653, meningioma 0.9955, no tumor 0.9996, pituitary 0.9998, macro 0.9900.
- The saved ROC figure rounds no tumor and pituitary to 1.000. The manuscript table uses the JSON values and says so.
- Wilson accuracy interval 0.9389–0.9602. Image-level bootstrap (1,000, seed 42): accuracy 0.9400–0.9600; macro-F1 0.9381–0.9592. These intervals assume independent slices.
- Specificity values in `workingmodel_scores.json` match the confusion matrix (glioma 1197/1200 = 0.9975).

Ablation (`ablation_results.json`), four epochs, 30% stratified Training subset, same 1,600 test images:

- Proposed short run 0.8762 accuracy. No ImageNet initialization 0.7100 (delta −0.1662).
- No class weights identical to the proposed short run, which matches inverse-frequency weights of 1 on a balanced subset.
- This protocol is not the 95.06% result. The manuscript keeps them apart.

Retrieval: 8/8 on the author-written queries at several k and filter settings; mean top-1 score 0.5929. Grounding: mean 11.0 sources with retrieval, 0 without; token overlap 1.0 with retrieval because the offline template inserts the retrieved text.

## Inconsistencies and how they were handled

- README and several internal drafts quote 94.94% accuracy, macro-F1 0.9481, and glioma recall 81.75% before the continuation. No separate prediction file for that checkpoint remains. The manuscript reports those three figures as project documentation and states they were not recomputed. All class-wise counts are from the retained post-continuation JSON.
- `brain_q1 (1).docx` cites the 2021 WHO summary as Acta Neuropathologica. The standard summary used here is Louis et al., Neuro-Oncology 2021;23(8):1231–1251, doi:10.1093/neuonc/noab106.
- Live GLOBOCAN fact-sheet counts differ slightly from the peer-reviewed table. The manuscript uses Bray et al., CA Cancer J Clin 2024: 321,476 cases and 248,305 deaths.
- Integer-index MSE, MAE, and R² were computed by `workingmodel_scores.py`. They are omitted as endpoints because the class index is an arbitrary nominal code.
- Earlier drafts said the final chunk count was unknown. The built index has exactly 20 chunks, one per document.

## References

Opened on the publisher or DOI record during this audit: Bouhafra & El Bahi 2025; Gagliardi et al. (BrAInVision) 2025; Amugongo et al. 2025; Nguezet et al., BioData Mining, early access 14 September 2026; Bray et al. 2024 (brain/CNS row of Table 1). Nguezet et al. is an early-access article and is described that way.

Not re-opened on the publisher page in this session, but used from stable bibliographic records: Louis 2021 Neuro-Oncology; Tejani CLAIM 2024; Selvaraju Grad-CAM 2017; He ResNet 2016; Russakovsky ImageNet IJCV 2015; Yu external-validation review 2022; Lewis RAG NeurIPS 2020; Szegedy label smoothing CVPR 2016; Loshchilov AdamW ICLR 2019; Reimers Sentence-BERT 2019; Douze FAISS 2024; Tjoa & Guan 2021; Varoquaux & Cheplygina 2022; Nickparvar Kaggle dataset.

## What this paper is, and what it is not

The verified contribution is an engineered, documented pipeline plus a careful reading of one public test folder and a small ablation. It is not a new architecture, not a patient-level study, and not a clinical validation. A methods journal can review it. A highly selective medical-image-analysis journal (Medical Image Analysis, IEEE TMI, or a clinical radiology journal) should be expected to reject it until there is an external cohort, a patient- or site-level split, repeated seeds, a quantitative explanation test, and a real report-evaluation study.

Closer current fits, still without a guarantee of acceptance:

- Journal of Imaging, Bioengineering, or Diagnostics, if the letter states the decision-support limits in the first paragraph.
- Biomedical Engineering Online or a similar applied-methods venue.
- Computers in Biology and Medicine or Journal of Imaging Informatics in Medicine only after external data and a retrieval/report study that is not written by the corpus author. Those journals already publish the stronger comparators cited here.

## Author items still blank

Names, affiliations, ORCID, funding, competing interests, contributor roles, ethics confirmation for secondary use of the public set, dataset-license statement, and a public code URL. Exact PyTorch build, CPU model, and latency were not in the metric files and are not invented in the paper.

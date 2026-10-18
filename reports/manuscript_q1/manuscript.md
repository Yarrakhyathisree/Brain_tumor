# TITLE
MRI-to-Insight: four-class brain MRI slice classification with Grad-CAM attribution and retrieval-grounded reporting

# SUBTITLE
A methods and evaluation study of a modular decision-support pipeline

# AUTHORS
Author names, affiliations, and corresponding-author details: [to be supplied].

# ABSTRACT
Background. Automated reading of brain magnetic resonance imaging (MRI) is commonly reported as a classification accuracy. A label and a confidence score do not show which image regions influenced the decision, and they do not connect that decision to a traceable textual source. This study evaluates a modular research pipeline, MRI-to-Insight, that keeps image classification, visual attribution, semantic retrieval, and structured reporting as separate steps.

Methods. The public Nickparvar Brain Tumor MRI collection was used as released: 5,600 JPEG slices for development and 1,600 held-out slices for testing, with 1,400 and 400 images in each of four folder labels (glioma, meningioma, no tumor, and pituitary tumor). A stratified 15% validation split of the official training partition (seed 42) was used for checkpoint selection. Images were converted to RGB, resized to 224 × 224, and normalized with ImageNet statistics. An ImageNet-initialized ResNet-18 with a four-unit head was trained with AdamW, label-smoothed cross-entropy, a two-epoch frozen-backbone warm-up, and cosine annealing, followed by a short glioma-weighted continuation. Grad-CAM was computed on the last residual block for the predicted class. Twenty curated educational documents were embedded with all-MiniLM-L6-v2 and indexed with FAISS exact inner-product search. The report generator received class probabilities and up to four retrieved passages, not the MRI pixels, and fell back to a deterministic template when no language-model key was available. A separate matched-budget ablation retrained variants for four epochs on a stratified 30% subset of the training partition.

Results. On the 1,600-image test partition, the retained checkpoint classified 1,521 slices correctly (accuracy 95.06%; macro-F1 0.9495). Glioma recall was 82.75% (331/400): 37 gliomas were called meningioma and 31 were called no tumor. One-vs-rest ROC-AUC was 0.9653 for glioma and 0.9900 macro-averaged. A Wilson 95% interval for accuracy was 0.9389–0.9602; an image-level bootstrap interval is reported with the caveat that slices may not be independent. In the four-epoch ablation, removing ImageNet initialization lowered accuracy from 87.62% to 71.00%. Those ablation scores are not the full-training result. Retrieval passed 8/8 author-designed queries. Because the index contains only 20 passages, that pass rate is a functional check on a very small corpus. Offline reports listed sources only when retrieval returned text. The token-overlap score of 1.0 under retrieval is expected for a template that inserts the retrieved text; it is not a test of language-model faithfulness.

Conclusions. The pipeline is a reproducible research demonstration that a slice classifier, a class-attribution map, and a source-linked note can be shown together. The evidence does not establish patient-level generalization, explanation correctness, report factuality, or clinical usefulness. The dominant residual error is missed glioma, including glioma slices labeled as no tumor.

# KEYWORDS
brain tumor; magnetic resonance imaging; ResNet-18; transfer learning; Grad-CAM; retrieval-augmented generation; FAISS; decision support

# H1
1. Introduction

Brain and central nervous system cancers were estimated at 321,476 new cases and 248,305 deaths worldwide in 2022 [1]. MRI remains central to the initial imaging assessment of intracranial masses because it depicts soft tissue without ionizing radiation. Imaging pattern, however, is not the same thing as a WHO diagnosis. The 2021 WHO classification of central nervous system tumors places histology and molecular markers inside the diagnostic definition [2]. A model that assigns a JPEG slice to one of four folder labels is therefore solving a dataset task, not issuing a neuropathological diagnosis.

Convolutional networks and transfer learning now dominate published brain-MRI classification studies. A systematic review of 60 papers from 2020 to January 2024 found wide variation in datasets, architectures, and evaluation protocols, which makes a headline accuracy difficult to transport from one paper to another [3]. External testing often lowers performance relative to the development set [4]. Reporting guidance for medical imaging artificial intelligence asks authors to separate data partitions, show failure cases, and avoid treating an explanation map as a clinical proof [5].

Two further gaps matter for the system studied here. First, a softmax score does not show the spatial support of a decision. Grad-CAM produces a class-specific map from gradients at a convolutional layer [6]. The map is an attribution, not a segmentation and not a radiologist’s region of interest. Second, a generated paragraph can sound clinical while resting on nothing the system retrieved. Retrieval-augmented generation was proposed to condition a language model on retrieved text [7]. In healthcare, reviews still find weak and non-standard evaluation of whether the generated text is actually supported [8].

Recent brain-MRI systems already combine explanation with text. BrAInVision pairs deep and hand-crafted features with Grad-CAM and feature-level explanations [9]. Nguezet and colleagues benchmark saliency methods, an atlas overlay, and language-model reports on contrast-enhanced T1-weighted tumor MRI [10]. Those papers mean that “classification plus a heatmap plus a narrative” is not an open invention. What can still be examined carefully is a smaller, fully specified pipeline: a single public four-class slice dataset, a documented training recipe, a class-aligned educational index of known size, an offline report path, and an explicit refusal to treat retrieval checks as clinical validation.

This paper reconstructs that pipeline from the implementation and from the saved evaluation files. The contributions are bounded.

1. A reproducible description of the classifier, the split, the loss, and the continuation stage, tied to the code that produced the retained checkpoint.
2. Held-out class-wise results, including the glioma errors that accuracy conceals, plus a separate matched-budget ablation that is not mixed with the full-training score.
3. A functional account of retrieval and offline reporting, including why an 8/8 query score and a token-overlap of 1.0 are weak evidence.

The work is a research-stage decision-support demonstration. It is not a medical device, and it has not been tested as one.

# H1
2. Related work

## H2
2.1 Slice classification on public brain MRI collections

Most deep-learning papers in this area train a convolutional network, often from an ImageNet initialization [11,12], to predict glioma, meningioma, pituitary tumor, or the absence of tumor on two-dimensional slices [3]. Residual networks remain a common baseline because the shortcut connection makes a moderately deep model straightforward to fine-tune [11]. Reported accuracies on the Nickparvar collection and on related public compilations are often high. Those numbers are not interchangeable. Studies differ in whether the official test folder is sealed, whether validation images are drawn from the test folder, whether augmentation is applied at test time, and whether the unit of splitting is the image or the patient. Patient identifiers are frequently absent, so image-level splits can place correlated slices on both sides of an evaluation [4,13].

This study does not add a new backbone. EfficientNet-B0 is present in the model factory and was not the architecture used for the reported checkpoint. No transformer, no ensemble, and no segmentation head was trained.

## H2
2.2 Explanation maps

Grad-CAM forms a channel weight by global-average-pooling the gradient of a chosen class score and then combines the resulting weights with the forward activations [6]. Medical reviews treat such maps as inspection tools whose agreement with human annotations has to be measured separately [14]. BrAInVision goes further than a single heatmap: it adds permutation importance and partial-dependence plots on hand-crafted features, and the authors report an independent set with tumor masks [9]. The present pipeline computes one Grad-CAM map per inference, for the predicted class, and does not score it against masks. The maps in this paper are qualitative.

## H2
2.3 Language-model reports and retrieval

Lewis and colleagues condition generation on retrieved passages so that a parametric model is not the only source of a statement [7]. Healthcare applications of that idea are already numerous, and the evaluation of grounding remains inconsistent [8]. Nguezet and colleagues take a different route from the one implemented here. Their language models receive a structured JSON summary of saliency and an atlas neighborhood; they do not retrieve passages from a class-indexed educational corpus, and their image cohort is a three-class contrast-enhanced T1 set rather than the four-class JPEG collection used here [10]. A numerical comparison of report quality would require a shared image set, a shared scoring rubric, and blinded readers. None of those were available.

The distinction claimed for MRI-to-Insight is therefore architectural and evaluative, not a claim of superiority. Image inference is finished before text is written. The note is conditioned on the predicted label, the probability vector, an optional free-text note, and the retrieved passages. If the hosted model is unavailable, a template still emits the same section headings and the same disclaimer.

# H1
3. Materials and methods

## H2
3.1 Design

MRI-to-Insight is a sequence of four modules (Figure 1). A slice is classified by ResNet-18. Grad-CAM is computed for the predicted class. A text query built from that class and any optional note is searched against a local index. A report writer consumes the classifier outputs and the passages. The writer never receives the image tensor. A Streamlit interface presents the image, the probabilities, the overlay, and the note. A FastAPI route exposes the same analysis for programmatic calls. The modules are not trained jointly. An error in the classifier selects the wrong region of the knowledge base and then the wrong note.

![Figure 1. Explanatory diagram of the implemented pipeline, reconstructed from the source modules. It is not an experimental result. Classification and Grad-CAM consume the image. Retrieval and report generation consume the predicted label, the probability vector, an optional note, and indexed text.](fig01_architecture.png)

## H2
3.2 Dataset

Experiments used the Brain Tumor MRI Dataset released by Nickparvar [15]. The snapshot evaluated here contained 7,200 JPEG images in four folders: glioma, meningioma, notumor, and pituitary. The official Training directory held 1,400 images per class (5,600 total). The official Testing directory held 400 images per class (1,600 total). These counts were confirmed by enumerating the image files in the directory recorded by the saved metric files. The unit of analysis is the slice. The release used here does not include a patient identifier, scanner, field strength, or sequence label, so patient-level independence cannot be verified. Folder labels were taken as the reference standard. No image was excluded, and no external cohort was added.

The integer order of the head is fixed in code: glioma 0, meningioma 1, no tumor 2, pituitary tumor 3. That order is an implementation detail. It is not an ordinal clinical scale, so error measured on the integer code is not used as a primary endpoint.

## H2
3.3 Partitioning

The official Testing directory was not used to update weights or to choose the primary checkpoint. From Training, a stratified split with validation fraction 0.15 and seed 42 allocated 1,190 images per class to fitting (4,760) and 210 per class to validation (840). Class weights for the loss were computed on the fitting labels only. Python, NumPy, and PyTorch were seeded with 42. Seeding does not remove non-determinism from every library or device.

Table 1. Image counts in the evaluated snapshot.

| Class | Fitting | Validation | Official test | Total |
| Glioma | 1,190 | 210 | 400 | 1,800 |
| Meningioma | 1,190 | 210 | 400 | 1,800 |
| No tumor | 1,190 | 210 | 400 | 1,800 |
| Pituitary tumor | 1,190 | 210 | 400 | 1,800 |
| Total | 4,760 | 840 | 1,600 | 7,200 |

The ablation reused the same official test directory after each variant had been trained. Test images did not enter the variant optimizers. Using one test directory for every comparison does mean that the test set informed interpretation across several looks. The ablation is therefore a controlled comparison under a stated budget, not an external validation.

## H2
3.4 Preprocessing and augmentation

Each file was opened and converted to three-channel RGB, because the pretrained backbone expects three channels. Conversion does not create a new MRI contrast. Images were resized to 224 × 224. Pixel values were scaled to [0, 1] by the tensor conversion and then normalized per channel:

EQ. (1)  For channel c, normalized intensity = (scaled intensity − mean_c) / sd_c, with means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

Fitting images, and only fitting images, received random rotation within ±10°, translation of up to 5% of width and height, and brightness and contrast jitter of 0.1. Validation and test images received resize, tensor conversion, and normalization only. Horizontal flips and large rotations were not used.

## H2
3.5 Classifier

The backbone was torchvision ResNet-18 initialized with its default ImageNet weights [11,12]. The 1,000-way fully connected layer was replaced by a linear layer of four outputs. For an input x the network emits logits z = f_θ(x) in R^4. The displayed probability is the softmax

EQ. (2)  Class probability p(c) = exp(z(c)) / sum over j of exp(z(j)). The predicted class is the index c with the largest p(c).

The maximum softmax value is shown as confidence. It was not temperature-scaled or otherwise calibrated against a clinical probability.

Training used class-weighted cross-entropy with label smoothing ε = 0.05 [16]. On a balanced fitting set the inverse-frequency weight of every class is 1, so the class-weight term does not change the primary loss relative to an unweighted loss. That fact is visible later in the ablation. The optimizer was AdamW with weight decay 1×10^−4, head learning rate 1×10^−3, and backbone learning rate 1×10^−4 after unfreezing [17]. The schedule was cosine annealing to a floor of 1×10^−6. Batch size was 32 and data-loader workers were 0. For the first two epochs only the new head was trainable. From epoch 3 the backbone was unfrozen and the optimizer and scheduler were rebuilt. The checkpoint with the highest validation accuracy was kept. Early stopping had a patience of four epochs without improvement. The configured maximum was 12 epochs. The retained primary run completed eight epochs and selected epoch 7, at a validation accuracy of 98.57%.

## H2
3.6 Glioma-weighted continuation

After that checkpoint was selected, a continuation routine reloaded it, unfroze the network, multiplied the glioma class weight by 2, and renormalized the weight vector to mean 1. Label smoothing was lowered to 0.02. Head and backbone learning rates were multiplied by 0.25. The maximum continuation length was five epochs with patience three. The saved continuation history contains four epochs. Validation accuracy rose to 98.93% at the first continuation epoch, and that state was written back to the checkpoint. Later continuation epochs did not replace it. The test metrics in Section 4 are this retained state, whose metadata mark the epoch as “ft-1”.

Project notes record a test accuracy of 94.94%, a macro-F1 of 0.9481, and a glioma recall of 81.75% before this continuation. Those three summaries are not stored as a separate prediction file in the repository snapshot examined for this manuscript, so they were not recomputed here. They are reported only as documentation of the intended before/after comparison. Every class-wise count below refers to the retained post-continuation checkpoint.

## H2
3.7 Grad-CAM

At inference, forward and backward hooks on the last block of layer4 capture activations A^k and the gradient of the predicted-class logit. The channel weight is the spatial mean of that gradient, which is the Grad-CAM definition [6]. The map is the ReLU of the weighted sum of activations, bilinearly resized to 224 × 224 and scaled to [0, 1]. The display overlay uses transparency 0.45. No mask metric (Dice, pointing-game, or deletion/insertion) was computed.

## H2
3.8 Knowledge base and retrieval

The corpus is 20 Markdown documents written for this project: four classes times five topics (overview, MRI appearance, clinical presentation, treatment, prognosis). Documents record source URLs. They are educational paraphrases, not a guideline repository and not a patient record. Chunking splits on headings and would window long sections at about 300 whitespace tokens with 50 tokens of overlap. In the built index every document remained a single passage, so the index contains 20 vectors. The embedding model is all-MiniLM-L6-v2 (384 dimensions) [18]. Vectors are L2-normalized. FAISS IndexFlatIP then ranks by inner product, which equals cosine similarity for normalized vectors [19].

The query string is the predicted class name plus the optional user note. The search returns a candidate pool and, when class filtering is on, places same-class passages first while still allowing other classes to fill unused slots. The default number of passages passed to the writer is four. With only five passages per class, a filtered top-4 already returns most of that class’s file.

Retrieval was checked with eight queries written for the corpus. A filtered case passed when the expected class was rank 1 and the expected topic appeared in the list. This is an author-designed functional test. It is not a sample of clinical questions drawn independently of the documents.

## H2
3.9 Report generation

The writer is instructed to return JSON with findings, a possible interpretation, suggested next steps, sources used, and a fixed disclaimer. The prompt forbids invented doses, survival figures, and definitive diagnoses, and it tells the model to use the retrieved context for medical claims. The configured hosted path is Anthropic Claude or, if that key is absent, Groq-hosted Llama 3.3 70B, at temperature 0.2. If the call fails, an offline template fills the same fields from the passages.

One saved example was produced through the Groq path. It was not scored by readers. The systematic grounding check in Section 4 used the offline template only: each class was rendered once with its retrieved passages and once with an empty retrieval list. Overlap was the fraction of content words in the interpretation (alphabetic tokens of length at least four, after a stop-word list) that also occur in the retrieved passage text. When retrieval is empty the denominator logic returns zero if the source token set is empty; the non-zero overlap reported without retrieval is the overlap of the template sentence against the passages that were held out of the prompt but still used as the reference text in the metric. That quantity measures template wording, not clinical correctness.

## H2
3.10 Ablation protocol

The ablation is a different experiment from Section 3.5. Each variant used ResNet-18, four epochs, early stopping disabled, batch size 32, seed 42, and a stratified 30% subset of Training before the 85/15 split. Evaluation used all 1,600 official test images. The factors removed or altered, one at a time, were ImageNet initialization, augmentation, label smoothing, class weights, the two-epoch head warm-up, and a glioma weight multiplier of 2 during this short run. The short-run glioma multiplier is not the continuation in Section 3.6.

## H2
3.11 Metrics

Primary classification metrics were accuracy, per-class precision, recall, and F1-score, macro-F1, and the confusion matrix. Specificity was computed one-vs-rest from the same matrix. ROC and precision-recall areas used the softmax scores in a one-vs-rest scheme. A Wilson interval used the normal approximation with z = 1.96 on the number of correct test images. A percentile bootstrap with 1,000 resamples of images and seed 42 was computed for accuracy and macro-F1. Because the resample treats slices as independent, the interval does not account for possible within-patient correlation and should be read as a description of this image set.

Auxiliary scores that treat the class index as a number (mean squared error, mean absolute error, and R^2 on the integer code) were produced by a score script. They are not reported as results. The class index order is arbitrary.

## H2
3.12 Software and hardware

The retained evaluations record the device as CPU. The exact processor model, the exact PyTorch build, and inference latency were not stored with the metrics. Training and indexing are deterministic only to the extent of the seed and the library versions used at the time; requirements.txt pins minimum versions rather than a lockfile. The random seed, class order, split fraction, and checkpoint metadata are in the repository.

# H1
4. Results

## H2
4.1 Training behavior

Figure 2 shows the accuracies that were retained. During the primary run, validation accuracy moved from 84.52% at epoch 1 to 96.19% at epoch 3, when the backbone was unfrozen, and reached 98.57% at epoch 7. Epoch 8 matched that validation accuracy and did not replace the checkpoint. The continuation then reached 98.93% validation accuracy on its first epoch. Training loss for the primary run was not stored in the history file that remains; continuation training loss fell from 0.1106 to 0.1002 across its four logged epochs while validation accuracy did not exceed the first continuation epoch. The validation scores are selection statistics. They are not the test result.

![Figure 2. Accuracy during the primary run (epochs 1–8) and the glioma-weighted continuation (plotted as epochs 9–12). The vertical line separates the two stages. The primary history file stored accuracy only. The selected primary checkpoint was epoch 7 (validation accuracy 98.57%). The retained checkpoint is continuation epoch 1 (validation accuracy 98.93%).](fig02_training_accuracy.png)

## H2
4.2 Held-out classification

On 1,600 official test images the retained checkpoint was correct on 1,521 images. Accuracy was 0.9506 (95.06%). Macro-F1 was 0.9495, equal to weighted F1 because the classes are balanced. Macro precision was 0.9535 and macro recall was 0.9506. Cohen’s kappa was 0.9342 and Matthews’ correlation coefficient was 0.9357. The Wilson 95% interval for accuracy was 0.9389 to 0.9602. The image-level bootstrap 95% interval was 0.9400 to 0.9600 for accuracy and 0.9381 to 0.9592 for macro-F1 (1,000 resamples). These intervals describe resampling of this test folder. They are not a patient-level or multi-site interval.

Table 2. Class-wise performance of the retained checkpoint on the official test partition.

| Class | Precision | Recall | F1 | Specificity | ROC-AUC | PR-AUC | Support |
| Glioma | 0.9910 | 0.8275 | 0.9019 | 0.9975 | 0.9653 | 0.9573 | 400 |
| Meningioma | 0.9095 | 0.9800 | 0.9434 | 0.9675 | 0.9955 | 0.9818 | 400 |
| No tumor | 0.9259 | 1.0000 | 0.9615 | 0.9733 | 0.9996 | 0.9987 | 400 |
| Pituitary tumor | 0.9876 | 0.9950 | 0.9913 | 0.9958 | 0.9998 | 0.9993 | 400 |
| Macro average | 0.9535 | 0.9506 | 0.9495 | 0.9835 | 0.9900 | 0.9843 | 1,600 |

Glioma is the weak class on recall and the strong class on precision: 331 true positives, 69 false negatives, and only 3 false positives. Meningioma recall is 0.9800 with 39 false positives, most of them from the glioma row. No-tumor recall on this folder is 400/400. Specificity for no tumor is 0.9733 because 32 other slices, 31 of them gliomas, were predicted as no tumor. A perfect row recall on a public folder is not a demonstration that the system excludes tumor in a clinical examination.

Figure 3 is the confusion matrix. Figure 4 shows the same class-wise scores graphically. Figure 5 is the saved one-vs-rest ROC plot. The plotted no-tumor and pituitary areas are rounded to 1.000 in the figure legend; the stored values are 0.9996 and 0.9998. The glioma curve is the one that leaves the top-left corner. Log loss of the softmax outputs on this test set was 0.1921. Calibration slope and a reliability diagram were not computed, so the log loss is reported only as a proper scoring rule, not as a calibration claim.

![Figure 3. Confusion matrix for the retained checkpoint on the official test partition (N = 1,600). Rows are folder labels and columns are predictions. Of 400 glioma slices, 69 were missed: 37 as meningioma, 31 as no tumor, and 1 as pituitary tumor.](fig03_confusion_matrix.png)

![Figure 4. Precision, recall, F1-score, and one-vs-rest specificity for the retained checkpoint. Glioma recall is the low bar. Specificity remains high for every class because each negative pool contains 1,200 images.](fig04_class_metrics.png)

![Figure 5. Saved one-vs-rest ROC curves from the working-checkpoint evaluation script, using softmax scores. Macro-averaged ROC-AUC was 0.9900. Legend values for no tumor and pituitary tumor are rounded; Table 2 gives the stored four-decimal values.](fig08_roc_curves.png)

Table 3. Confusion matrix (rows, reference; columns, prediction).

| Reference | Pred. glioma | Pred. meningioma | Pred. no tumor | Pred. pituitary |
| Glioma | 331 | 37 | 31 | 1 |
| Meningioma | 3 | 392 | 1 | 4 |
| No tumor | 0 | 0 | 400 | 0 |
| Pituitary tumor | 0 | 2 | 0 | 398 |

If the documented pre-continuation recall of 81.75% is accurate, the continuation corresponds to about four additional glioma true positives (327/400 to 331/400) and a change in accuracy from 94.94% to 95.06%, which is two additional correct images on 1,600. That arithmetic shows a small shift concentrated on the targeted class, not a change in the error mode. Thirty-one glioma slices remain predicted as no tumor.

## H2
4.3 Matched-budget ablation

Under the four-epoch, 30%-subset protocol, the unmodified recipe reached 87.62% accuracy, macro-F1 0.8738, and glioma recall 75.25%. Removing ImageNet initialization produced 71.00% accuracy, macro-F1 0.7005, and glioma recall 48.25% (absolute drops of 16.62, 17.33, and 27.00 percentage points). No other single change was of that size. Removing the head warm-up raised accuracy to 89.69%. Removing augmentation raised it to 88.75%, with glioma recall falling to 73.00%. Removing label smoothing raised accuracy to 88.19%. Removing class weights reproduced the unmodified scores exactly, as expected on a balanced subset. Doubling the glioma weight inside this short run lowered accuracy to 87.06% and glioma recall to 73.25%.

![Figure 6. Test accuracy of each matched-budget variant on the same 1,600 test images. The navy bar is the unmodified short-run recipe (87.6%). The orange bar is training without ImageNet initialization (71.0%). These accuracies are not the 95.06% full-training result.](fig05_ablation_accuracy.png)

Table 4. Matched-budget ablation. Each row is one four-epoch training run on a stratified 30% subset, scored on the full official test set.

| Variant | Accuracy | Macro-F1 | Glioma recall | Δ accuracy (pp) |
| Proposed short-run recipe | 0.8762 | 0.8738 | 0.7525 | 0.00 |
| No ImageNet initialization | 0.7100 | 0.7005 | 0.4825 | −16.62 |
| No augmentation | 0.8875 | 0.8852 | 0.7300 | +1.13 |
| No label smoothing | 0.8819 | 0.8793 | 0.7625 | +0.57 |
| No class weights | 0.8762 | 0.8738 | 0.7525 | 0.00 |
| No head warm-up | 0.8969 | 0.8947 | 0.7775 | +2.07 |
| Glioma weight ×2 during the short run | 0.8706 | 0.8685 | 0.7325 | −0.56 |

The favorable short-run results for “no warm-up” and “no augmentation” do not license deleting those choices from the longer primary recipe. The budget is four epochs on 30% of the data, each variant was run once, and the same test folder was reused. The result that is stable enough to state plainly is the pretraining contrast: within this budget, ImageNet initialization accounted for a large share of the accuracy.

## H2
4.4 Retrieval

All eight designed queries passed under the default setting (k = 4, class filter), without the class filter, and at k = 1, 2, and 8. Rank-1 was the expected class in every case, so the mean top-1 score stayed 0.5929 and the pass rate could not move. The top-1 scores on individual queries ranged from 0.3649 (a meningioma dural-tail query) to 0.7059 (a glioma MRI query) in the saved validation file. With five passages per class, returning the matching class at rank 1 on queries written from those passages is a low bar. The check shows that the index loads and that obvious queries hit the intended class. It does not estimate retrieval precision on unseen questions.

## H2
4.5 Offline report behavior

Across the four class-conditional offline reports, the mean number of listed source URLs was 11.0 when passages were retrieved and 0.0 when the retrieval list was emptied. The disclaimer string was present in both conditions. Content-word overlap between the interpretation and the retrieved text was 1.0 with retrieval, because the template places retrieved wording into that section. Overlap against the same reference text when the list was emptied averaged 0.4107 (glioma 0.2857, meningioma 0.2857, no tumor 0.5000, pituitary 0.5714), which is shared boilerplate rather than retrieved evidence. Figure 7 shows the source counts.

![Figure 7. Number of source URLs written into the offline template for each class, with retrieved passages and with an empty retrieval list. Source listing tracks retrieval. The count is not a measure of clinical correctness.](fig06_grounding_sources.png)

A separate saved note was generated with the Groq path for a meningioma example at softmax confidence 0.93. The note names meningioma, lists public source URLs, and includes the required disclaimer. No reader study scored that note, and the screenshot review of the running application showed the offline path when no API key was configured. Hosted generation is implemented. It is not the evaluated reporting condition.

## H2
4.6 Qualitative attribution

Figure 8 shows four saved overlays whose filenames record a correct predicted class. The glioma example is correct at a softmax confidence of 0.364, so a true positive can still be an uncertain one. The meningioma, no-tumor, and pituitary examples are correct at 0.972, 0.902, and 0.915. The no-tumor file contains a visible publisher watermark. That observation is a property of the JPEG, not a measurement of whether the network used the watermark. No deletion experiment was run. The heatmaps are consistent with the classifier having spatial preferences; they do not confirm that the highlighted tissue is the lesion.

![Figure 8. Four saved Grad-CAM overlays from the project sample folder. Each filename records a prediction that matched the folder label and the softmax confidence of that prediction. These files store the overlay, not a paired unannotated original. The maps were not compared with expert contours.](fig07_gradcam_examples.png)

End-to-end execution was demonstrated in the Streamlit application: upload, class probabilities, overlay, and a structured note with a downloadable Markdown report. Latency, memory, and throughput were not measured and are not reported.

# H1
5. Discussion

The retained model agrees with the folder label on 95.06% of the official test slices, with a macro-F1 of 0.9495. That is a strong image-level result on a balanced public folder. It is also an incomplete description. Glioma recall of 82.75% means 69 of 400 glioma slices are assigned to another label, and 31 of those are assigned to no tumor. In any workflow that surfaces “no tumor” as a suggestion, those 31 cases are the errors that matter more than the accuracy headline. High glioma precision (0.9910) means that a positive glioma call is rarely a false positive on this folder. The operating problem is under-calling glioma, not over-calling it.

The continuation stage was aimed at that under-call. The only fully recomputed test file is the post-continuation checkpoint. The documented movement, if taken at face value, is about one percentage point of glioma recall and 0.12 percentage points of accuracy. The confusion matrix after continuation still has the same error pattern. A weight change of this size, evaluated once on the same test folder, is a sensitivity experiment. It is not evidence that class reweighting solves glioma detection.

The ablation separates transfer learning from the other training switches, and it does so under a budget that must not be quoted as the system’s accuracy. ImageNet initialization is the only removal that collapses performance inside four epochs. Warm-up, augmentation, and label smoothing are second-order on this short run, and two of them point slightly against the primary recipe. A single run cannot distinguish a real effect from seed noise. The honest use of Table 4 is to justify pretrained initialization and to stop any claim that the primary hyperparameter set was uniquely optimal.

Retrieval and reporting do what the code specifies, and the measurements show the limits of that specification. Twenty passages and eight in-family queries cannot miss the matching class once the class name is in the query and the filter prefers that class. A template that copies retrieved sentences will score a perfect token overlap by construction. The useful observation in Figure 7 is narrower: the offline note lists sources when, and only when, passages are supplied, and it keeps the disclaimer either way. A hosted-model example exists and was not audited sentence by sentence. Healthcare reviews of retrieval-augmented generation already warn that this is the unsolved part of the design [8].

Comparison with BrAInVision and with the saliency-to-report benchmark of Nguezet and colleagues is a comparison of scope [9,10]. Those systems add feature-level explanations or an atlas and, in one case, a segmentation head and mask overlap. This system adds a class-indexed local corpus and a deterministic fallback, and it evaluates the classifier on a sealed four-class test folder with a published confusion matrix. Neither design has been shown to be more accurate on the other’s data. Publishing a 95% accuracy next to another paper’s 97% F1 would imply a contest that was not run.

The ROC areas are high, including 0.9653 for glioma, while glioma recall at the default argmax threshold is 0.8275. There is no contradiction. The area summarizes all thresholds. The deployed decision is one threshold, the argmax. A probability that ranks glioma above the other classes on average can still lose the argmax on the slices that become meningioma or no tumor. Threshold tuning on the test set was not performed, and it would not be a valid way to improve the headline number.

Public JPEG folders also admit shortcuts. The saved no-tumor overlay visibly contains a watermark. Similar collections have been shown, in the wider literature, to reward acquisition marks, black borders, and site effects when labels and sites are entangled [13]. This study did not test shortcut reliance. It also did not have the metadata that would let a site-stratified analysis be done. Both are reasons to treat 95.06% as a result on this release, not as a property of brain MRI in general.

# H1
6. Limitations and future work

The following limits follow from what was implemented and what was saved.

The reference standard is a folder label on a public JPEG, not a pathology-confirmed diagnosis, and not a full multi-sequence examination. Patient identity is unknown, so leakage across the official split cannot be excluded. There is no external institution.

The test folder was used for the final score and again for every ablation variant. Uncertainty intervals resample images. They do not capture training-seed variance, because each recipe was run once.

Grad-CAM was not compared with expert contours or with a quantitative faithfulness test. One displayed no-tumor example contains a watermark, which is a reminder that non-anatomical pixels are present. It is not, by itself, proof that the model used them.

The knowledge base is 20 project-written documents. The retrieval test was written against those documents. Report evaluation did not include blinded clinicians, contradiction checks, or a claim-level entailment score. The language-model path is optional and was not the condition under which the overlap metric was computed.

No latency, memory, or failure-under-shift measurement was stored. Exact library builds were not locked to the metric files.

Work that would change the strength of the paper, and that has not been done, includes: a patient-level or site-level split where identifiers exist; a second public cohort scored without retuning; repeated training seeds; a quantitative explanation protocol; a retrieval set written by someone who did not author the corpus; and a reader study of report statements against the passages. Those items are recommendations. They are not implied results.

# H1
7. Conclusion

MRI-to-Insight classifies a single brain MRI slice with an ImageNet-initialized ResNet-18, displays a Grad-CAM map for the predicted class, retrieves up to four passages from a 20-document educational index, and drafts a structured note with an offline fallback. On the official 1,600-image test partition the retained checkpoint reached 95.06% accuracy and a macro-F1 of 0.9495. Glioma recall was 82.75%, and 31 glioma slices were predicted as no tumor. A separate four-epoch ablation attributed a 16.62-point accuracy drop to the removal of ImageNet initialization. Retrieval and offline source listing behaved as implemented on a small, author-designed check. These findings support technical feasibility of the modular workflow on this dataset. They do not support a claim of clinical validation, robustness, or superiority over other explainable reporting systems.

# H1
Declarations

Ethics approval and consent to participate. [To be completed by the authors.] The images are from a public, previously released collection of JPEG slices. This manuscript does not report a new prospective collection of identifiable patient data. Institutional requirements for secondary use of public imaging data should be confirmed before submission.

Consent for publication. Not applicable to identifiable persons. [Confirm against the dataset license.]

Data availability. The images are the Brain Tumor MRI Dataset distributed by Nickparvar on Kaggle [15]. The evaluated file counts are those in Section 3.2. Processed predictions beyond the saved metric files were not required for the tables in this paper.

Code availability. Implementation, configuration, and evaluation scripts are in the project repository that accompanies this manuscript. A public archival URL: [to be supplied]. The retained weights are a local checkpoint and are not, by themselves, a reproducibility package until the library versions used at training are recorded.

Competing interests. [To be supplied. Use “The authors declare no competing interests.” only if that statement is true.]

Funding. [To be supplied. If there was no dedicated grant, say so explicitly.]

Authors’ contributions. [To be supplied using the contributor taxonomy required by the target journal.]

Acknowledgements. [Optional.]

# H1
References

[1] Bray F, Laversanne M, Sung H, Ferlay J, Siegel RL, Soerjomataram I, Jemal A. Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. CA Cancer J Clin. 2024;74(3):229-263. doi:10.3322/caac.21834.

[2] Louis DN, Perry A, Wesseling P, Brat DJ, Cree IA, Figarella-Branger D, et al. The 2021 WHO Classification of Tumors of the Central Nervous System: a summary. Neuro Oncol. 2021;23(8):1231-1251. doi:10.1093/neuonc/noab106.

[3] Bouhafra S, El Bahi H. Deep learning approaches for brain tumor detection and classification using MRI images (2020 to 2024): a systematic review. J Imaging Inform Med. 2025;38(3):1403-1433. doi:10.1007/s10278-024-01283-8.

[4] Yu AC, Mohajer B, Eng J. External validation of deep learning algorithms for radiologic diagnosis: a systematic review. Radiol Artif Intell. 2022;4(3):e210064. doi:10.1148/ryai.210064.

[5] Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell. 2024;6(4):e240300. doi:10.1148/ryai.240300.

[6] Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: visual explanations from deep networks via gradient-based localization. In: Proceedings of the IEEE International Conference on Computer Vision (ICCV); 2017. p. 618-626. doi:10.1109/ICCV.2017.74.

[7] Lewis P, Perez E, Piktus A, Petroni F, Karpukhin V, Goyal N, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. In: Advances in Neural Information Processing Systems (NeurIPS); 2020.

[8] Amugongo LM, Mascheroni P, Brooks S, Doering S, Seidel J. Retrieval augmented generation for large language models in healthcare: a systematic review. PLOS Digit Health. 2025;4(6):e0000877. doi:10.1371/journal.pdig.0000877.

[9] Gagliardi M, Maurmo D, Ruga T, Vocaturo E, Zumpano E. BrAInVision: a hybrid explainable artificial intelligence framework for brain MRI analysis. Image Vis Comput. 2025;161:105629. doi:10.1016/j.imavis.2025.105629.

[10] Nguezet PV, Fute ET, Brima Y, Azanguezet BM, Atemkeng M. From visual saliency to anatomical explanation: generating textual diagnostic reports from brain MRIs with saliency-grounded LLMs. BioData Min. Published online 14 September 2026. doi:10.1186/s13040-026-00601-w. Early-access version; the final version of record may be edited by the publisher.

[11] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR); 2016. p. 770-778. doi:10.1109/CVPR.2016.90.

[12] Russakovsky O, Deng J, Su H, Krause J, Satheesh S, Ma S, et al. ImageNet large scale visual recognition challenge. Int J Comput Vis. 2015;115(3):211-252. doi:10.1007/s11263-015-0816-y.

[13] Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. NPJ Digit Med. 2022;5:48. doi:10.1038/s41746-022-00592-y.

[14] Tjoa E, Guan C. A survey on explainable artificial intelligence (XAI): toward medical XAI. IEEE Trans Neural Netw Learn Syst. 2021;32(11):4793-4813. doi:10.1109/TNNLS.2020.3027314.

[15] Nickparvar M. Brain Tumor MRI Dataset [dataset]. Kaggle; 2021. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset.

[16] Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z. Rethinking the inception architecture for computer vision. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR); 2016. p. 2818-2826. doi:10.1109/CVPR.2016.308.

[17] Loshchilov I, Hutter F. Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR); 2019.

[18] Reimers N, Gurevych I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In: Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP); 2019. p. 3982-3992. doi:10.18653/v1/D19-1410.

[19] Douze M, Guzhva A, Deng C, Johnson J, Szilvasy G, Mazare PE, et al. The Faiss library. arXiv:2401.08281. 2024. doi:10.48550/arXiv.2401.08281.

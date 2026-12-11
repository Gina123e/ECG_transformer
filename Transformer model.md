# Abstract
Can attention-based temporal modeling improves external generalization over established ResNet1D and BiLSTM baselines?
# 1. Introduction

Accurate interpretation of 12-lead electrocardiograms (ECGs) supports the detection of cardiac abnormalities. Deep learning has advanced automated ECG analysis: [[#^ribeiro2020|Ribeiro et al. (2020)]] developed a neural network to identify six common ECG abnormalities, while [[#^vaid2023|Vaid et al. (2023)]] introduced HeartBEiT, a pretrained vision transformer for detecting hypertrophic cardiomyopathy, reduced left ventricular ejection fraction, and ST-elevation myocardial infarction. However, strong performance within one dataset does not ensure reliable transfer to other clinical settings, motivating evaluation across datasets with naturally occurring distribution shifts ([[#^wantlin2023|Wantlin et al., 2023]]). Three challenges are particularly relevant.

Challenge 1. **Distribution shift.** Differences in patient populations and recording settings can alter ECG distributions across clinical sources. Models may consequently learn source-dependent patterns that do not transfer to external cohorts. [[#^leinonen2024|Leinonen et al. (2024)]] showed that conventional cross-validation can overestimate ECG classification performance on data from new sources, highlighting the need for external evaluation.

Challenge 2. **Class imbalance.** ECG datasets often contain substantially fewer examples of rare abnormalities than of common conditions. This imbalance limits the training evidence available for minority classes and can cause standard loss functions to favor frequent classes ([[#^singstad2025|Singstad and Muten, 2025]]).

Challenge 3. **Subtle morphological differences.** Some cardiac rhythms exhibit similar waveform patterns, while recordings within the same class can vary considerably. The combination of inter-class similarity and intra-class variability complicates the learning of discriminative ECG representations ([[#^mantravadi2024|Mantravadi et al., 2024]]).

**Needs revision**. To improve ECG representation learning and address class imbalance, we propose a CNN–Transformer with two stages of temporal feature fusion. The model first embeds non-overlapping signal patches and adds positional information. A CNN then extracts local waveform patterns and combines neighboring patch features to provide broader temporal context. Local self-attention further refines these features within fixed two-token windows using input-dependent attention weights. A classification token aggregates information across all tokens, and its representation is concatenated with max-pooled patch features to combine a global summary with prominent local responses. Class-weighted cross-entropy reduces the dominance of frequent classes during training. We evaluate the model on PTB-XL and two external datasets, Chapman–Shaoxing and Georgia, using macro-F1 to assess performance across classes and examine cross-dataset generalization.
 
 
 what did our model evaluate?
  main contributions.
    - proposed a new design of fusion. adopted 2 stage fusion strategies-CNN and transformer. CNN fused xx timepoints ; attention fused 2 patches
    - Our model better than baselines and other models
    - Use gradient and attention to get which time window matters for different cluster
    - use ablation to test which lead matters
    - Inspire others to fuse temporal information.

1) Our model has advantages in identifying some diseases conditions, eg., better performance of classifying CD in Chapman dataset. 
 







# 2. Related Works

## 2.1. Benchmarking ECG Classification

 [[#^strodthoff2021|Strodthoff et al. (2021)]] addressed the difficulty of comparing ECG classifiers under inconsistent experimental protocols by establishing a reproducible benchmark on PTB-XL. Their framework defines common prediction tasks, uses patient-disjoint data partitions, and evaluates models with macro-AUC and bootstrap confidence intervals. The recommended protocol assigns folds 1–8 to training, fold 9 to validation, and fold 10 to testing. Comparisons of convolutional, recurrent, and feature-based methods identified ResNet and Inception-based networks as strong baselines. The released preprocessing, training, and evaluation code provides a common basis for assessing architectural changes and motivates the inclusion of competitive CNN baselines.

## 2.2. Local and Multi-Scale Temporal Attention

[[#^cheng2023|Cheng et al. (2023)]] proposed MSW-Transformer to capture ECG features at different temporal scales. The model computes self-attention within local windows of different lengths and combines the resulting representations through a trainable feature fusion module. Different window sizes provide complementary temporal context, allowing the model to represent signal patterns with different durations. The learned fusion weights control the contribution of each scale to classification. The authors also visualize attention scores to examine the waveform regions emphasized by different windows. This work provides an ECG-specific basis for using local attention and learned feature fusion in temporal modeling.

## 2.3. Representation Learning and External Generalization

[[#^wantlin2023|Wantlin et al. (2023)]] introduced BenchMD to evaluate medical learning methods under limited labels and naturally occurring distribution shifts. The benchmark covers 19 datasets across seven modalities. For ECG, it uses PTB-XL as the source dataset and harmonizes diagnostic labels with external datasets, including Chapman–Shaoxing and Georgia. These datasets differ in patient populations, acquisition settings, and annotation schemes. Its self-supervised baselines first learn representations from unlabeled source data, then use source labels to train a linear classifier on frozen features or fine-tune the model. External datasets are subsequently used for inference without additional training. This protocol motivates evaluating ECG models on independent cohorts to assess generalization beyond an internal test split.



# 3. Method

## 3.1. Architecture Overview

We develop a CNN–Transformer model for four-class ECG classification in [[#^fig1|Fig 1]]. The model processes a 12-lead recording through patch embedding, positional encoding, CNN fusion, Transformer fusion, and a prediction head. Patch embedding converts disjoint signal segments into feature vectors. CNN fusion combines neighboring patch features and adjusts their channel weights, while Transformer fusion learns content-dependent interactions within local token pairs and aggregates information through a classification token. The prediction head combines the classification token with temporally pooled features to produce recording-level class probabilities.


![[Pasted image 20261207001755.png]]

**Fig 1** Overview of the proposed CNN transformer architecture. ^fig1

## 3.2. Patch Embedding and Positional Encoding

Let $\mathbf{X}\in\mathbb{R}^{T\times C}$ denote a normalized ECG segment containing the first five seconds of a recording sampled at 500 Hz, where $T=2500$ and $C=12$. We divide the signal into $N=100$ non-overlapping temporal patches of $P=25$ samples. Each patch contains all 12 leads and is flattened into $\mathbf{x}_i\in\mathbb{R}^{PC}$. A shared projection, followed by layer normalization and GELU, maps each patch to a $d=256$-dimensional embedding:

$$
\mathbf{e}_i=\operatorname{GELU}\!\left(
\operatorname{LN}(\mathbf{x}_i\mathbf{W}_E)
\right).
$$

Here, $\mathbf{W}_E\in\mathbb{R}^{300\times256}$. The projection is implemented as a bias-free one-dimensional convolution with kernel size and stride both equal to 25, without padding. Layer normalization operates over the feature dimension of each token. Each initial embedding therefore depends only on its own patch. This representation combines measurements across leads within a 50-ms segment and reduces the temporal sequence from 2500 samples to 100 tokens.

We add sinusoidal positional encoding before CNN fusion:

$$
\mathbf{z}_i=\mathbf{e}_i+\alpha\mathbf{p}_i.
$$

$$
p_{i,2j}=\sin\left(\frac{i-1}{10000^{2j/d}}\right).
$$

$$
p_{i,2j+1}=\cos\left(\frac{i-1}{10000^{2j/d}}\right).
$$

where $j=0,\ldots,d/2-1$, and $\alpha$ is a learned scalar initialized to one. The sinusoidal vectors are fixed; the scalar controls their contribution relative to the signal features. Adding positions at this stage makes temporal location available to both fusion modules. The resulting sequence is $\mathbf{Z}\in\mathbb{R}^{100\times256}$.

## 3.3. CNN Fusion

Independent patch embedding does not directly model patterns that cross patch boundaries. We therefore apply a convolution along the token dimension:

$$
\mathbf{F}=\operatorname{GELU}\!\left(
\operatorname{BN}\!\left(\operatorname{Conv1D}_{7}(\mathbf{Z})\right)
\right).
$$

The bias-free convolution has 256 input and output channels, kernel size seven, stride one, and padding three. It combines features from seven neighboring positions while preserving the 100-token sequence. Batch normalization and GELU normalize and transform the fused features. Shared convolutional filters allow the same local pattern detector to operate throughout the recording.

We then apply squeeze-and-excitation (SE) to adjust channel importance using recording-level context. The module averages $\mathbf{F}$ over its token dimension and maps the resulting descriptor through two fully connected layers:

$$
\mathbf{s}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{f}_i.
$$

$$
\mathbf{r}=\operatorname{GELU}\left(\operatorname{FC}_{256\rightarrow32}(\mathbf{s})\right).
$$

$$
\mathbf{a}=\sigma\left(\operatorname{FC}_{32\rightarrow256}(\mathbf{r})\right).
$$

$$
\mathbf{h}_i=\mathbf{f}_i\odot\mathbf{a}.
$$

Here, $\mathbf{r}$ is the 32-dimensional hidden representation, $\sigma$ denotes sigmoid, and $\odot$ denotes elementwise multiplication. The reduction ratio is eight. The channel weights are shared across positions within a recording and vary between recordings. Thus, the convolution provides local feature fusion, while SE conditions channel weighting on all 100 positions. The output is $\mathbf{H}\in\mathbb{R}^{100\times256}$.

## 3.4. Transformer Fusion

The Transformer refines the CNN features through content-dependent attention, allowing feature interactions to adapt to each input. We prepend a learned classification token $\mathbf{c}\in\mathbb{R}^{256}$ to obtain $\mathbf{U}^{(0)}=[\mathbf{c};\mathbf{H}]\in\mathbb{R}^{101\times256}$. Positional encoding is applied only before CNN fusion; no additional positional vector is added at this stage.

The encoder contains two blocks, each with four attention heads and a head dimension of 64. For each head, learned affine projections produce query, key, and value matrices from the normalized input. Masked attention is computed as

$$
\operatorname{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V})
=\operatorname{softmax}\!\left(
\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{64}}+\mathbf{M}
\right)\mathbf{V},
$$

where $\mathbf{M}$ is zero for allowed connections and negative infinity otherwise. Patch tokens are divided into 50 fixed, non-overlapping pairs, $(1,2),(3,4),\ldots,(99,100)$. Each patch query attends only to the two patch tokens in its pair. The classification token attends to all patch tokens and itself, whereas patch queries cannot attend to the classification token. This connectivity provides a global readout without broadcasting the classification token back into the patch sequence. Pair boundaries remain unchanged across both blocks.

Each block uses pre-normalization and residual connections. Let $\mathcal{D}$ denote dropout:

$$
\widetilde{\mathbf{U}}^{(\ell)}
=\mathbf{U}^{(\ell-1)}+
\mathcal{D}\left(
\operatorname{MSA}_{\mathbf{M}}\!\left(\operatorname{LN}(\mathbf{U}^{(\ell-1)})\right)
\right),
$$

$$
\mathbf{U}^{(\ell)}
=\widetilde{\mathbf{U}}^{(\ell)}+
\mathcal{D}\left(
\operatorname{FFN}\!\left(\operatorname{LN}(\widetilde{\mathbf{U}}^{(\ell)})\right)
\right).
$$

The block index is $\ell=1,2$. Here, $\operatorname{MSA}_{\mathbf{M}}$ concatenates the four head outputs and projects them back to 256 dimensions. The feed-forward network uses two linear layers with dimensions $256\rightarrow2048\rightarrow256$, with GELU and dropout between them. Dropout is also applied to attention weights and residual branch outputs, with rate 0.3 throughout the encoder.

## 3.5. Prediction Head and Output

We combine the final classification token with elementwise max pooling over the 100 final patch tokens. For each feature channel $j$, we compute

$$
m_j=\max_{1\leq i\leq N}u^{(2)}_{i,j}.
$$

The pooled vector is concatenated with the classification token:

$$
\mathbf{g}=\operatorname{Concat}\left(\mathbf{u}^{(2)}_0,\mathbf{m}\right).
$$

The resulting vector has 512 dimensions. The classification token provides an attention-based summary, while max pooling retains the strongest activation of each feature across time. Their concatenation combines a global summary with features that may occur within a short interval. A two-layer prediction head first computes a 128-dimensional hidden vector and then produces four logits:

$$
\mathbf{q}=\operatorname{GELU}\left(\operatorname{FC}_{512\rightarrow128}(\operatorname{LN}(\mathbf{g}))\right).
$$

$$
\mathbf{o}=\operatorname{FC}_{128\rightarrow4}\left(\operatorname{Dropout}_{0.3}(\mathbf{q})\right).
$$

For the single-label classification task, the output probabilities and predicted class are

$$
\hat{\mathbf{p}}=\operatorname{softmax}(\mathbf{o}).
$$

$$
\hat{y}=\underset{c\in\{1,2,3,4\}}{\arg\max}\;\hat{p}_c.
$$

The four classes correspond to Normal, conduction disturbance (CD), ST/T change (STTC), and hypertrophy (HYP).

## 3.6. Training Objective

We optimize all trainable components jointly using class-weighted cross-entropy. Class weights are computed from the training set as $w_c=n_{\mathrm{Normal}}/n_c$, where $n_c$ is the number of training recordings in class $c$. These weights increase the contribution of less frequent classes without using validation or test counts.

For a mini-batch of $B$ recordings with class labels $y_b$, the loss is

$$
\mathcal{L}
=-\frac{\sum_{b=1}^{B}w_{y_b}\log\hat{p}_{b,y_b}}
{\sum_{b=1}^{B}w_{y_b}}.
$$

The denominator normalizes the loss by the total target-class weight in the mini-batch. This objective jointly trains the patch encoder, positional scale, CNN and SE modules, Transformer encoder, classification token, and prediction head.

**Training strategy**. Early stopping was triggered when the validation macro-F1 score failed to improve for 12 consecutive epochs.

## 3.7 Hyperparameter Search

We conduct a staged hyperparameter search using PTB-XL folds 1–8 for training and fold 9 for validation. We first evaluate nine learning-rate and weight-decay combinations, fixing dropout at 0.3, FFN width at 2048, and class weights to the Normal-to-class training-count ratios. Dropout and FFN width are then tuned sequentially, retaining the two best configurations at each stage. The top two of the resulting 19 unique configurations are compared using mean validation macro-F1 across seeds 42, 43, and 44. With the selected hyperparameters fixed, we search 18 class-weight combinations with the Normal weight fixed at 1. The two best weight settings and the frequency-ratio baseline undergo the same three-seed confirmation. All runs use AdamW and a batch size of 64, stopping after 100 epochs or 12 consecutive epochs without a decrease in training loss, with no minimum improvement threshold. Checkpoints and final configurations are selected by validation macro-F1.


_**Table 1_. Hyperparameter search space and fixed training settings.**^table1

| Parameter                   | Search space or fixed setting                                                            |
| --------------------------- | ---------------------------------------------------------------------------------------- |
| Learning rate               | 0.0001, 0.0003, 0.001                                                                    |
| Weight decay                | 0.001, 0.01, 0.05                                                                        |
| Dropout                     | 0.1, 0.2, 0.3, 0.4                                                                       |
| FFN dimension               | 512, 1024, 2048                                                                          |
| Normal class weight         | 1                                                                                        |
| CD class weight             | 2, 5, 6.6876                                                                             |
| STTC class weight           | 2, 5, 5.6742                                                                             |
| HYP class weight            | 2, 4.7626                                                                                |
| Optimizer                   | AdamW                                                                                    |
| Batch size                  | 64                                                                                       |
| Confirmation seeds          | 42, 43, 44                                                                               |
| Maximum epochs              | 100                                                                                      |
| Early stopping              | No decrease in training loss for 12 consecutive epochs; no minimum improvement threshold |
| Checkpoint selection        | Highest validation macro-F1                                                              |
| Training / validation split | PTB-XL folds 1–8 / fold 9                                                                |

_3 loss weights( 6.6876, 5.6742,4.7626) are computed as the number of Normal training samples divided by the number of samples in the corresponding class. The class-weight search contains 18 combinations._

# 4. Data Exploration

## 4.1 Data 

**Datasets.** We used three public 12-lead ECG datasets. [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) contains 10-second ECG recordings with clinical annotations and was used for training, validation, and internal testing. [Chapman–Shaoxing](https://physionet.org/content/ecg-arrhythmia/1.0.0/) contains ECG recordings collected in China, while [Georgia](https://physionet.org/content/challenge-2021/1.0.3/) contains recordings from the southeastern United States. These two datasets were used for external evaluation to assess model performance across different clinical populations.

_**Table 2**_. Data summary. ^table2

| Dataset             | Record Count |  Individuals | Normal |    CD |  STTC |   HYP | Usage                                      |
| ------------------- | -----------: | -----------: | -----: | ----: | ----: | ----: | ------------------------------------------ |
| PTB-XL              |       17,763 |       15,896 | 11,497 | 1,732 | 2,076 | 2,458 | Training, validation, and internal testing |
| Georgia 12-Lead ECG |        8,361 | Not verified |  3,593 | 1,133 | 2,171 | 1,464 | External testing                           |
| Chapman-Shaoxing    |        8,795 | Not verified |  5,616 | 1,145 | 1,239 |   795 | External testing                           |
_A supplementary explanation_

We follow BenchMD’s single-label mapping and retain four target categories: **Normal** (the mapped normal ECG category), **CD** (conduction disturbance), **STTC** (ST-segment and/or T-wave changes), and **HYP** (hypertrophy-related ECG findings). 

**A. PTB-XL.** The Word document lists 21,837 records from an older version. Version 1.0.3 contains 38 fewer records following duplicate removal. In our local copy, 30 records have missing header or waveform files. Another 4,006 records fall outside the four target classes: Normal, CD, STTC, and HYP. Therefore, the retained count is **21,837 − 38 − 30 − 4,006 = 17,763**.
**B. Georgia ECG.** The Word document lists 10,344 records. In our local copy, 225 records have missing header files. Among the remaining 10,119 records, 1,758 have labels outside the four target classes. Therefore, the retained count is **10,344 − 225 − 1,758 = 8,361**.

**C. Chapman-Shaoxing.** All 10,247 records listed in the Word document have paired header and waveform files in our local copy. Of these, 1,452 have labels outside the four target classes. Therefore, the retained count is **10,247 − 1,452 = 8,795**. Move this to the appendix.

###  PTB-Xl Dataset Split

The official PTB-XL folds assign all ECG records from the same individual to the same partition to prevent patient-level **data leakage**. Folds 1–8 are used for training, fold 9 for validation, and fold 10 for internal testing.
![[Pasted image 20261207025632.png]]
_**Fig 2**_. PTB-XL data split. ^fig2


| Partition     | Official Folds | Individuals | Records | Normal |    CD |  STTC |   HYP |
| ------------- | -------------- | ----------: | ------: | -----: | ----: | ----: | ----: |
| Training      | 1–8            |      12,665 |  14,183 |  9,233 | 1,383 | 1,626 | 1,941 |
| Validation    | 9              |       1,628 |   1,783 |  1,126 |   173 |   224 |   260 |
| Internal Test | 10             |       1,603 |   1,797 |  1,138 |   176 |   226 |   257 |
| Total         | 1–10           |      15,896 |  17,763 | 11,497 | 1,732 | 2,076 | 2,458 |
_**Table 3**. PTB-XL dataset split_^table3
### ECG Waveform

00001 record. Frequency: 500 Hz. Label: Normal. 
Take an example of one record (Frequency: 500 Hz. Label: Normal, time duration: 10s). 
12 Leads records voltage waveform of cardiac activity within 10s. The six limb leads (I, II, III, aVR, aVL, and aVF) view the heart in the frontal plane, while the six chest leads (V1–V6) view it in the horizontal plane. Each lead therefore provides a different directional view of the same heart’s electrical activity in [[#^6d1d3e|Table S1]]. 



![[Pasted image 20261203034139.png]]
_**Fig 3**_. Distribution shift across different datasets.  Normalized ECG signals over the first 10 seconds in lead V4 for the conduction disturbance (CD) class across PTB-XL, Chapman-Shaoxing, and Georgia. Solid lines show pointwise medians, and shaded bands indicate the 10th–90th percentiles across recordings. Recordings are aligned by start time, without heartbeat alignment. Chapman-Shaoxing shows a wider amplitude spread than the other two datasets.^Fig3 ^62cfd2

## 4.2 Data preprocessing

**Normalization.** ECG can vary within one class across individuals, devices and hospitals in [[#^351392|Fig 4]]. To ensure consistent input scaling, we normalized the PTB-XL validation and test sets and the external Chapman–Shaoxing and Georgia datasets using normalization parameters derived from the PTB-XL training set. One example of normalized ECG signals is in [[#^62cfd2|Fig 3]]. In our task, we only select the first **5s** signals. 
![[Pasted image 20261205172614.png]]
_**Figure 4_. Within-class distribution differences across datasets.** Normalized lead V4 signals from the conduction disturbance (CD) class exhibit different amplitude spreads across PTB-XL, Chapman–Shaoxing, and Georgia. Chapman–Shaoxing shows the widest spread, whereas Georgia shows the narrowest. These differences illustrate that signals with the same diagnostic label can vary across datasets even after normalization, motivating external evaluation of model generalization.^fig4 ^351392

**Input Representation**. 
     - X: N x 2500 x 12
     - y: N x 1



# 5. Results.

## 5.1 Performance
We compared the V2 convolution–Transformer model with BiLSTM and ResNet for four-class ECG classification on the PTB-XL, Chapman–Shaoxing, and Georgia test datasets. V2 achieved Macro-F1 scores of **0.4532 (95% CI: 0.4265–0.4764), 0.4122 (0.4012–0.4231), and 0.4629 (0.4524–0.4733)**, respectively. ResNet achieved the highest Macro-F1 point estimate on PTB-XL, BiLSTM on Chapman–Shaoxing, and V2 on Georgia. However, all six paired confidence intervals for V2-minus-baseline Macro-F1 differences included zero. Thus, these results did not establish consistent overall Macro-F1 superiority or equivalence between the models.

Class-specific analysis showed that V2 performed best on Normal and struggled most with HYP. Normal F1 scores were 0.7583, 0.7657, and 0.6278 across the three datasets, whereas HYP F1 scores were 0.2685, 0.1508, and 0.2683. The clearest class-specific advantage occurred in **CD classification on Chapman–Shaoxing**: V2 exceeded BiLSTM by 0.0756 F1 units (paired 95% CI: 0.0495–0.1022) and ResNet by 0.0538 (0.0311–0.0777). On Georgia, V2 also achieved higher balanced accuracy, equivalent to macro-recall, than BiLSTM and ResNet, with differences of 0.0147 (0.0022–0.0264) and 0.0166 (0.0053–0.0273), respectively. Across all three datasets, V2 had higher Normal-class precision and specificity than both baselines, with paired intervals excluding zero. This indicated fewer abnormal ECGs being misclassified as Normal, although it did not translate into consistently higher Normal-class F1.

Confusion matrices revealed substantial misclassification between abnormal classes. On Chapman–Shaoxing, 43.67% of CD records were classified as STTC. Among HYP records, 36.23% were classified as STTC and 32.33% as Normal. Performance trade-offs were also evident: ResNet achieved higher Macro-AUROC than V2 on all three datasets, with paired intervals excluding zero, while V2 had lower HYP F1 than BiLSTM on both external datasets.

Overall, **V2 demonstrated selective advantages in CD classification on Chapman–Shaoxing, class-balanced recall on Georgia, and reducing abnormal-to-Normal misclassification, but did not consistently outperform BiLSTM and ResNet across datasets and metrics**. Confidence intervals were obtained using 1,000 paired bootstrap resamples, clustered by patient for PTB-XL and Chapman–Shaoxing and by record for Georgia. These intervals quantify test-sampling uncertainty conditional on the fixed seed-44 checkpoints, exclude training variability, and were not adjusted for multiple comparisons.
![[Pasted image 20261207155855.png]]
![[Pasted image 20261207160251.png]]
![[Pasted image 20261207160309.png]]
![[Pasted image 20261207160327.png]]

![[Pasted image 20261207160413.png]]
![[Pasted image 20261207160511.png]]

Current benchmarking showed that transformer didn't get better performance than LSTM and ResNet. There're serval potential reasons: 
**R1. Temporal aggregation and the incremental contribution of attention.** All three architectures can aggregate information across the complete 5-s ECG segment. Although ResNet’s final convolutional feature has a local theoretical receptive field of 74 ms, global pooling combines features across the entire record. BiLSTM integrates bidirectional sequence context, while V2 obtains global dependencies through SE gating, CLS attention, and pooling. Thus, V2’s performance cannot be explained simply by a shorter overall temporal context. Within V2’s local content pathway, convolution already combines seven patches spanning 350 ms. Because neighboring convolutional features overlap substantially, fixed two-token attention expands this support to only 400 ms. This modest increase may limit the additional benefit of local attention, although attention can still provide content-dependent feature weighting. A controlled ablation retaining the CNN, global readout, and other components is required to test this explanation.


**R2. Training-data scale and overfitting.** V2 contains approximately 3.25 million parameters and was trained from scratch on 14,204 records from 12,685 patients. This combination may constrain data efficiency and make it difficult to realize the potential benefits of the attention-based architecture. The learning curves showed decreasing training loss alongside increasing validation loss during later epochs, consistent with overfitting. However, evaluation used the restored best-validation checkpoint, and this trajectory does not establish that insufficient data caused the observed differences between V2 and the baselines. Moreover, V2 incorporates a convolutional inductive bias, so conclusions about the data requirements of purely attention-based models do not transfer directly. Training-size learning curves and repeated-seed experiments would help determine whether additional data improves V2’s relative performance.

**R3. Class imbalance and heterogeneous classification difficulty.** Normal accounted for 65.12% of training records, whereas CD, STTC, and HYP accounted for 9.74%, 11.48%, and 13.67%, respectively. This imbalance may contribute to uneven learning across classes, despite class-weighted training and the equal class contributions used in Macro-F1. Nevertheless, sample counts alone cannot explain the results: HYP had more training examples than either CD or STTC but consistently yielded the lowest V2 F1. Confusion matrices also revealed substantial errors between abnormal classes, rather than only misclassification into Normal. Differences in class separability, label definitions, and cross-dataset distributions are therefore additional possibilities. These factors remain unverified explanations and warrant targeted error analysis rather than attributing the performance limitations solely to class imbalance.
## 5.2 Hyperparameters Searching



## 5.3 Exploration of Potential Mechanism
Current benchmarking showed that transformer didn't get better performance than LSTM and ResNet. There're serval potential reasons: 
**R1. Temporal aggregation and the incremental contribution of attention.** All three architectures can aggregate information across the complete 5-s ECG segment. Although ResNet’s final convolutional feature has a local theoretical receptive field of 74 ms, global pooling combines features across the entire record. BiLSTM integrates bidirectional sequence context, while V2 obtains global dependencies through SE gating, CLS attention, and pooling. Thus, V2’s performance cannot be explained simply by a shorter overall temporal context. Within V2’s local content pathway, convolution already combines seven patches spanning 350 ms. Because neighboring convolutional features overlap substantially, fixed two-token attention expands this support to only 400 ms. This modest increase may limit the additional benefit of local attention, although attention can still provide content-dependent feature weighting. A controlled ablation retaining the CNN, global readout, and other components is required to test this explanation.
![[Pasted image 20261207171327.png]]
## 5.3.1 **Hypothesis I.** 
Patch embedding and CNN fusion module has already aggregate enough information, transformer can't extract additive information. 

Based on this hypothesis, I did ablation experiments to test whether Patch embedding and CNN Fusion module extracted enough information.  The first ablation experiment showed that ablating positional encoding, CNN fusion module or transformer module will not deduce macro-F1 significantly. This proved that these modules are processing redundant information, not generating additive new features. 
![[Pasted image 20261207171341.png]]
![[Pasted image 20261207171351.png]]

To further explain, I used Grad-CAM to conduct gradient analysis to show that contributions of each features in CNN and transformer. 


Which one is better to fuse temporal information? 


### 5.3.2 Hypothesis II
Small training data size and overfitting

**R2. Training-data scale and overfitting.** V2 contains approximately 3.25 million parameters and was trained from scratch on 14,204 records from 12,685 patients. This combination may constrain data efficiency and make it difficult to realize the potential benefits of the attention-based architecture. The learning curves showed decreasing training loss alongside increasing validation loss during later epochs, consistent with overfitting. However, evaluation used the restored best-validation checkpoint, and this trajectory does not establish that insufficient data caused the observed differences between V2 and the baselines. Moreover, V2 incorporates a convolutional inductive bias, so conclusions about the data requirements of purely attention-based models do not transfer directly. Training-size learning curves and repeated-seed experiments would help determine whether additional data improves V2’s relative performance.

### 5.3.3. Hypothesis III
Imbalanced Class Samples
All of 3 data size have small proportion of normal samples, which is a hard task. Even though we used a weighted loss function to give more penalty to abnormal classes, it's still tough to predict correctly.



**R3. Class imbalance and heterogeneous classification difficulty.** Normal accounted for 65.12% of training records, whereas CD, STTC, and HYP accounted for 9.74%, 11.48%, and 13.67%, respectively. This imbalance may contribute to uneven learning across classes, despite class-weighted training and the equal class contributions used in Macro-F1. Nevertheless, sample counts alone cannot explain the results: HYP had more training examples than either CD or STTC but consistently yielded the lowest V2 F1. Confusion matrices also revealed substantial errors between abnormal classes, rather than only misclassification into Normal. Differences in class separability, label definitions, and cross-dataset distributions are therefore additional possibilities. These factors remain unverified explanations and warrant targeted error analysis rather than attributing the performance limitations solely to class imbalance.

## 5.5 Features Importance
## 5.4 Subgroup Analysis


## Interpretation


Macro F1 is main metric. PTB

|                                                         | PTBXL | Shaoxing | Gerogia |
| ------------------------------------------------------- | ----- | -------- | ------- |
| CNN/Resnet. ongoing                                     |       |          |         |
| BiLSTM. nogoing                                         |       |          |         |
| V0. CNN-transformer(overlapped patch+pos)               | done  | done     |         |
| V0. CNN-transformer(fused patch+ no pos). ongoing       |       |          |         |
| V1.CNN-transformer(no overlap patch+pos). nogoing       | done  | task2    | task 3  |
| V1.1CNN-tranformer(no overlap patch+no pos)             |       |          |         |
| V0.1CNN-transformer(overlap patch + no pos)             |       |          |         |
| V2.CNN-transformer(no overlap patch+pos+weight pooling) | done  |          |         |
| V6. CNN tranformer(patch fuse+pos). task 3.             |       |          |         |


1) Attention. which correlation is maxim. Add ablation.  mask one patch; 
2) Which temporal patch is important. Use Gad to find which temporal and ablation to find most important. Use a score ranking. What's meaning of this temporal positional embedding? Biological activity
3) ablation one lead. 
4) 4 classes relationship. early diagnose,  For different abnormal conditions, which patch is most important relative to normal?
# Conclusion

# Discussion
1) Model scalability
2) 
**2. Why did Transformer fusion not consistently improve Macro-F1?**
The module ablations showed no consistent Macro-F1 benefit from retaining Transformer fusion. We consider two possible explanations, although the current experiments do not establish their causal effects.

**Overlap in local temporal modeling.** The CNN and local attention operate on strongly overlapping temporal neighborhoods. The nominal local support increases from 350 ms after convolution to 400 ms after two-token attention, excluding global SE modulation. Similar gradient-sensitivity patterns are consistent with overlapping positional sensitivity, but do not demonstrate that the modules learn identical features. Local attention may therefore provide limited complementary information, despite changing class-specific predictions. Future work could retain the CNN for local waveform modeling and use larger or multi-scale attention windows to capture relationships across broader temporal contexts, following ECG-specific multi-scale designs. [Cheng et al., 2023](https://arxiv.org/abs/2306.12098) Controlled window comparisons should preserve the CNN, FFNs and global readout to isolate the contribution of local inter-patch attention.

**Limited and imbalanced training data.** The available training data may be insufficient to estimate the additional Transformer parameters reliably, particularly for underrepresented abnormalities. The observed late-training divergence between training and validation loss is consistent with overfitting, but does not establish data scarcity as its cause. Larger and more diverse cohorts, especially additional abnormal recordings, and label-preserving ECG augmentation could improve training coverage. If data acquisition is constrained, physiologically informed simulation could supplement real training data; simulator-guided synthesis has previously been explored for heartbeat classification. [Golany et al., 2020](https://proceedings.mlr.press/v119/golany20a.html) Its usefulness for our four-class, 12-lead task would require validation of class-specific morphology, cross-lead consistency and performance on real external data. Learning curves across training-set sizes and repeated seeds would help determine whether data availability limits the benefit of attention.

# Availability
**Data Availability.** The 12-lead ECG recordings used in this study are publicly available through PhysioNet. We used [PTB-XL (version 1.0.3)](https://physionet.org/content/ptb-xl/1.0.3/) for model development and internal evaluation, and Chapman–Shaoxing recordings from the [ECG-arrhythmia database (version 1.0.0)](https://physionet.org/content/ecg-arrhythmia/1.0.0/) and Georgia recordings from the [PhysioNet/Computing in Cardiology Challenge 2021 public training release (version 1.0.3)](https://physionet.org/content/challenge-2021/1.0.3/) for external evaluation. Harmonized labels for Normal, CD, STTC, and HYP were obtained from [BenchMD](https://github.com/rajpurkarlab/BenchMD/tree/2d1fe92290c65b685ad524b2f3c42306c704e212/src/datasets/ecg).

**Code Availability**. 

# Supplementary 

Table 1. Data quality
Table 2. supplementary of 3 data.

# Acknowledge 
This project was designed by Machine Learning Course including XiaoWei Zhan, Montilo Abblo etc. TA gave help on technical.

## Author Contributions

Jiafeng Liao independently designed the study, developed the methodology, implemented the software, processed the data, conducted the experiments, analyzed and visualized the results, and wrote and revised the manuscript.

## References


Ribeiro, A. H., et al. (2020). [Automatic diagnosis of the 12-lead ECG using a deep neural network](https://doi.org/10.1038/s41467-020-15432-4). *Nature Communications*, **11**, 1760. ^ribeiro2020

Vaid, A., et al. (2023). [A foundational vision transformer improves diagnostic performance for electrocardiograms](https://doi.org/10.1038/s41746-023-00840-9). *npj Digital Medicine*, **6**, 108. ^vaid2023

Wantlin, K., et al. (2023). [BenchMD: A Benchmark for Unified Learning on Medical Images and Sensors](https://arxiv.org/abs/2304.08486). *arXiv preprint*, arXiv:2304.08486. ^wantlin2023

Leinonen, T., et al. (2024). [Empirical investigation of multi-source cross-validation in clinical ECG classification](https://doi.org/10.1016/j.compbiomed.2024.109271). *Computers in Biology and Medicine*, **183**, 109271. ^leinonen2024

Singstad, B.-J., and Muten, E. M. (2025). [Assessing the Impact of Downsampled ECGs and Alternative Loss Functions in Multi-Label Classification of 12-Lead ECGs](https://doi.org/10.1007/s13239-025-00797-8). *Cardiovascular Engineering and Technology*, **16**(5), 599–610. ^singstad2025

Mantravadi, A., et al. (2024). [CLINet: A novel deep learning network for ECG signal classification](https://doi.org/10.1016/j.jelectrocard.2024.01.004). *Journal of Electrocardiology*, **83**, 41–48. ^mantravadi2024

Strodthoff, N., et al. (2021). [Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL](https://doi.org/10.1109/JBHI.2020.3022989). *IEEE Journal of Biomedical and Health Informatics*, **25**(5), 1519–1528. ^strodthoff2021

Cheng, R., et al. (2023). [MSW-Transformer: Multi-Scale Shifted Windows Transformer Networks for 12-Lead ECG Classification](https://arxiv.org/abs/2306.12098). *arXiv preprint*, arXiv:2306.12098. ^cheng2023

Wantlin, K., et al. (2023). [BenchMD: A Benchmark for Unified Learning on Medical Images and Sensors](https://arxiv.org/abs/2304.08486). *arXiv preprint*, arXiv:2304.08486. ^wantlin2023


# Supplementary


|Lead|Plane|Conventional view or region|Representative interpretive use|
|---|---|---|---|
|I|Frontal|Lateral|QRS axis and lateral ST–T changes|
|II|Frontal|Inferior|P-wave morphology, rhythm assessment, and inferior ST–T changes|
|III|Frontal|Inferior|Inferior ST–T changes, interpreted with II and aVF|
|aVR|Frontal|Right-superior|Limb-lead polarity and electrical orientation|
|aVL|Frontal|High lateral|Lateral ST–T changes and QRS voltage|
|aVF|Frontal|Inferior|QRS axis and inferior ST–T changes|
|V1|Horizontal|Right parasternal; traditionally septal|Atrial waveform morphology and ventricular conduction|
|V2|Horizontal|Left parasternal; traditionally septal|R-wave progression and anterior/septal ST–T changes|
|V3|Horizontal|Anterior|Anterior ST–T changes and R-wave progression|
|V4|Horizontal|Anterior|Anterior ST–T changes and R-wave progression|
|V5|Horizontal|Lateral|Lateral ST–T changes and left ventricular voltage|
|V6|Horizontal|Lateral|Lateral ST–T changes, QRS voltage, and ventricular conduction|

_**Table S1_. Detailed explanation of the standard 12 ECG leads.** The six limb leads provide frontal-plane views, whereas the six precordial leads provide horizontal-plane views. These views offer complementary information for assessing rhythm, conduction, and waveform morphology. Anatomical labels indicate conventional interpretive groupings rather than exclusive recording territories: each lead records a body-surface potential difference influenced by electrical activity throughout the heart. Interpretation therefore relies on patterns across multiple leads. Lead aVR provides a right-superior view and is not a dedicated right ventricular lead.^tables1 ^6d1d3e


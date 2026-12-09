# D256 W2 model architecture figure

Status: generated and inspected. Root and independent visual QA passed: fixed pairs, query/key orientation, 2×2 attention, scaling by √64, retained token count, dimensions, CLS connectivity and CLS-plus-max readout all match the implementation.

Output: [PNG architecture figure](d256_w2_architecture_v1.png), 1752 × 897 px, SHA256 6f1c1baf2832c643719e6aba7ec67b32880b256139498ae2bf9687ebb411a045. Original generator output retained at /Users/s441944/.codex/generated_images/01a2487d-89dc-7c51-8c60-07d877dca156/exec-672921fd-03ca-4584-965a-6d67008efb49.png.

Requested style reference: /var/folders/5w/vk8w36ms7lg4857_5bhcjncm0000gr/T/codex-clipboard-dbf517fb-fe0b-4ae1-9783-70c0771c48b4.png. Reference is for layout only; its MSW multi-branch architecture is not the implemented model.

Method: built-in image_gen (imagegen skill), new figure from a code-verified specification. No model, training source, checkpoint, or search plan was changed. The figure uses a generic class-weighted CE label. The completed search selected Normal/CD/STTC/HYP weights [1,5,2,4.762615859938208]; this does not change the depicted architecture.

## Source audit

- Model: models/patch25_transformer_v10.py, SHA256 4c067cb7eff68b72f1048698de83f7ebeb381182d7ae55f0242da56119cc48b6.
- Frozen search model: models/search_patch25_v10_w2_weighted.py, SHA256 ccdf8bbabb35a392c19c3962f91d005a4f181fc23d1e42dba631753bd0c04185.
- Independent architecture review: PASS. W2 uses fixed pairs (P1,P2), (P3,P4), ..., (P99,P100), identical in both encoder layers. Each query attends to both keys within its pair, including itself. The two output tokens remain distinct; 100 patch outputs are retained.
- CLS globally reads all patch tokens; patch queries do not read CLS. Pooling concatenates CLS with temporal max over patch outputs only.
- CNN local receptive field is 201 samples; two adjacent token supports span 226 samples (452 ms at 500 Hz) in interior positions. This is not the full model's strictly local receptive field: SE uses global temporal pooling for channel gates. Timing support is deliberately omitted from the figure to avoid this ambiguity.

## Suggested figure caption

Architecture of the D256 W2 CNN–Transformer for 12-lead ECG classification. Two convolutional layers and a squeeze-and-excitation module produce 100 temporal feature tokens of dimension 256. A learned classification token and sinusoidal positional encoding are added before two Transformer encoder blocks. Patch self-attention is restricted to 50 fixed windows of two adjacent tokens, with unchanged window boundaries across encoder layers. Within each window, both tokens attend to both keys and retain separate outputs. The classification token reads the full sequence without broadcasting information back to patch tokens. The final classification token is concatenated with max-pooled patch features and passed to a classification head to produce four logits.

## Generation prompt

Create a polished publication-style scientific MODEL ARCHITECTURE DIAGRAM for a compact 12-lead ECG CNN–Transformer. Landscape canvas, approximately 16:9, high resolution, white background, clean flat vector-like shapes, crisp dark thin outlines, pastel peach/pale yellow/turquoise/lavender/rose fills, readable professional sans serif type, generous whitespace. Three dashed rounded stage containers arranged horizontally with black forward arrows, similar to an academic architecture figure. English labels only. This is a NEW diagram of the implementation specified here; do not invent multiscale branches or learned branch-weight fusion.

Top title, small but clear: "CNN–Transformer with Two-Patch Window Attention"
Main row left to right:
INPUT outside stages: a small stacked ECG waveform icon labeled "12-lead ECG", and below "5 s · 500 Hz" and "12 × 2500".
STAGE 1, title "Convolutional tokenization": peach box "Conv1D × 2" with small labels "k=51, s=25" and "k=7, s=1", then a small box "SE", then label "100 × 256", then pale yellow box "Add CLS + positional encoding", output label "101 × 256". Each convolution includes BN and GELU; a concise footnote inside stage "BN + GELU after each convolution". No separate raw non-overlapping patch-splitting layer, because convolution produces overlapping features.
STAGE 2, title "Local temporal attention": turquoise tall block "Transformer encoder × 2"; inside in legible stacked rows: "LayerNorm → W2 multi-head attention → Residual" and "LayerNorm → FFN → Residual". Small line "D=256 · 4 heads · FFN=2048". Make "W2" and "2 patches per window" particularly prominent in bold teal. Output "101 × 256". A thin connector leads downward from W2 attention to the enlarged explanatory panel described below.
STAGE 3, title "Readout & classification": split encoder output into two paths, a lavender box "CLS token" with "256", and a light green box "Max over 100 patch tokens" with "256"; both merge into "Concat" labeled "512". Arrow to compact purple "MLP" labeled "512 → 128 → 4". Arrow to rose output outside or at right edge "Normal · CD · STTC · HYP" and "4 logits". Ensure this is CLS plus Max, NOT mean pooling and NOT attention-weighted pooling.

BOTTOM half is the most visually emphasized explanatory INSET, directly connected to W2 attention, title "Two adjacent patches interact within each fixed window". Make this broad and extremely readable, not cluttered.
Left of inset show a row of patch tokens, paired in three distinct tinted rounded containers:
a highlighted teal container enclosing exactly P1 and P2 with a bold bidirectional arrow between them, label "Window 1";
next enclosing exactly P3 and P4 with bidirectional arrow, label "Window 2";
ellipsis then enclosing P99 and P100 with bidirectional arrow, label "Window 50".
No arrows between different containers. Label below: "50 fixed, non-overlapping windows · 2 patch tokens per window".
Center/right zoom for a single pair: exact 2×2 attention matrix labelled query rows "P1", "P2" and key columns "P1", "P2", all FOUR entries colored teal; text "Each query attends to both patches" and equation "A = softmax(Q K^T / √64)". Under matrix "2 × 2 attention per head". Show two output token boxes P1′ and P2′ beside it, clear that both survive; label "100 patch tokens retained".
At bottom of inset, two short fine-print lines:
"Same window boundaries in both encoder layers."
"CLS reads all patch tokens; patch tokens do not attend to CLS."
The main story: convolution combines temporal context first; two-patch local attention adaptively combines neighboring token features again. W2 is fixed pair attention, NOT a sequential moving scan, NOT shifted windows, and NOT merging/downsampling 100 tokens into 50.
Optionally a small unobtrusive training-only box at bottom right outside inference row: "Class-weighted cross-entropy" receiving two arrows labelled "logits" and "labels". Do not show a loss signal directly from raw ECG. Do not specify weight values, as loss-weight search is running. Omit this training box if space would compromise readability.

Must be accurate and elegant: shapes aligned, no overlapping text, horizontal text, ample spacing. No multi-scale parallel transformers, no multi-window fusion block, no stage softmax over branches, no dense arrows that imply global patch attention, no biological anatomy photo, no artificial shadows/3D, no claims of improved performance, no invented model acronym. Prioritize the enlarged paired-token attention panel and 2×2 matrix.


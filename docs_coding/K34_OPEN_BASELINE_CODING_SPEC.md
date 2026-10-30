# K34 Open Baseline — Coding Specification

## 1. Mục tiêu

Tài liệu này dành cho coding agent trong VSCode để triển khai **K34 Open Baseline** trong repository:

```text
trisle0805/RAD-colab
```

Mục tiêu của Open Baseline là tạo một mô hình **knowledge-guided multimodal fusion thông thường** để so sánh với mô hình chính của luận văn.

Open Baseline **vẫn sử dụng tri thức y khoa dưới dạng proposition queries**, nhưng **không ép chẩn đoán phải đi qua scalar proposition evidence scores**.

Câu hỏi thực nghiệm mà baseline này phục vụ:

> Nếu bỏ hard proposition bottleneck và cho classifier sử dụng latent representation trực tiếp, năng lực chẩn đoán thay đổi bao nhiêu?

Đây là baseline để đo **diagnostic cost của proposition bottleneck**.

---

# 2. Phạm vi công việc của coding agent

Coding agent chỉ được sửa hoặc tạo **source code trong repository**.

Không xử lý trong đợt này:

- Google Drive;
- đường dẫn Colab;
- mount artifact;
- checkpoint cụ thể;
- đường dẫn dataset thật;
- đường dẫn model trên Drive;
- notebook thực nghiệm;
- cách gọi script trong Colab;
- lựa chọn file kết quả;
- cách gom kết quả cho Khối C;
- baseline MedCLIP / BioMedCLIP / PubMedCLIP;
- code evaluation Khối C.

Các phần trên sẽ được thiết kế trong notebook thực nghiệm riêng sau khi source code Open Baseline được kiểm tra xong.

---

# 3. Base branch

Ưu tiên tạo branch mới từ:

```text
RAD-colab-enhanced
```

Base commit đã được review:

```text
3d81c5a03cb47df5a171846aa8520dd67cd40826
```

Lý do:

- đã có proposition knowledge base loader;
- đã có pipeline tạo proposition query;
- đã có multimodal patient memory;
- đã có image/text encoder infrastructure;
- đã có train/validation/test framework tương đối sạch;
- không cần phần segment-query bổ sung của branch `RAD-colab-segment-query`.

Không phát triển trực tiếp trên:

```text
main
WS
P1
P2
```

Không sửa baseline RAD gốc.

---

# 4. Nguyên tắc kiến trúc

## 4.1. Mô hình chính của luận văn

```text
Medical propositions
        ↓
fixed proposition queries

Image → image representation ─┐
                              ├→ proposition-conditioned processing
Text  → text representation  ─┘
                              ↓
                  scalar proposition evidence
                              ↓
                   hard proposition bottleneck
                              ↓
                      disease classifier
                              ↓
                          diagnosis
```

Điểm quan trọng:

> Disease prediction chỉ được phép sử dụng proposition evidence scores.

## 4.2. Open Baseline

```text
Medical propositions
        ↓
fixed proposition queries

Image → image patch embeddings ─┐
                                ├→ concatenate patient memory
Text  → text token embeddings  ─┘
                                ↓
                   proposition cross-attention
                                ↓
             latent proposition representations
                                ↓
                       simple pooling
                                ↓
                   disease linear classifier
                                ↓
                       disease logits
                                ↓
                           softmax
                                ↓
                          diagnosis
```

Nói ngắn gọn:

> Proposition vẫn hướng dẫn model đọc dữ liệu bệnh nhân, nhưng classifier được phép sử dụng latent representation trực tiếp thay vì chỉ được nhìn scalar proposition scores.

---

# 5. Forward path bắt buộc

Giả sử:

- batch size: `B`;
- số proposition: `J`;
- embedding dimension: `D`;
- số disease: `C`.

Không hard-code:

```text
J = 1436
C = 47
D = 768
```

trong logic model.

Các giá trị phải lấy từ tensor/config/data.

---

# 6. Proposition query

Mỗi proposition có một query:

```text
q_j ∈ R^D
```

Nguồn query:

```text
canonicalDescription
    ↓
Bio_ClinicalBERT pretrained
    ↓
CLS embedding
    ↓
q_j
```

Ràng buộc:

- encode một lần;
- freeze;
- không nhận gradient từ diagnosis loss;
- không chứa disease name do code tự chèn;
- không có projection layer mới sau CLS;
- không mean-center toàn bộ query matrix;
- không thêm learnable query embedding.

Nếu source branch có helper kiểu:

```python
frozen = frozen - frozen.mean(dim=0, keepdim=True)
```

thì **không dùng bước mean-centering đó cho Open Baseline**.

---

# 7. Patient representation

## 7.1. Image branch

Giữ cùng image encoder policy với mô hình chính.

```text
image
  ↓
ResNet50 pretrained
  ↓
spatial feature map
  ↓
flatten thành image tokens
  ↓
projection về D
```

Output:

```text
H_img ∈ R^(B × L_img × D)
```

Freeze policy:

- backbone ResNet50 frozen;
- projection về `D` trainable.

Không tự thêm CNN block, attention block, MLP sâu hay pooling mới.

## 7.2. Text branch

```text
patient caption
   ↓
disease-name masking
   ↓
Bio_ClinicalBERT
   ↓
token embeddings
```

Output:

```text
H_txt ∈ R^(B × L_txt × D)
```

Freeze policy:

- ClinicalBERT blocks 1–10 frozen;
- blocks 11–12 trainable.

Phải dùng **cùng disease-name masking logic** với mô hình chính.

Không được để Open Baseline đọc trực tiếp tên disease trong caption nếu mô hình chính đã mask.

Nếu masking code hiện nằm ngoài source branch được chọn, hãy port chính xác logic đó. Không tự thiết kế masking rule mới.

---

# 8. Multimodal patient memory

Ghép image tokens và text tokens:

```python
memory = torch.cat([image_tokens, text_tokens], dim=1)
```

Shape:

```text
memory ∈ R^(B × L × D)
L = L_img + L_txt
```

Phải có padding mask đúng cho text PAD tokens.

Image tokens không bị padding mask.

Không được:

- mean-pool image/text trước cross-attention;
- concat pooled image vector với pooled text vector rồi bỏ token-level representation;
- dùng disease label làm query;
- thêm modality-specific disease classifier riêng.

---

# 9. Cross-attention

Open Baseline phải dùng **cùng loại proposition-conditioned cross-attention với mô hình chính final**, không lấy nguyên decoder của RAD gốc.

Cấu hình cần giữ:

- query = proposition embeddings;
- key/value = multimodal patient memory;
- embedding dimension = `D`;
- 8 attention heads;
- 1 cross-attention layer;
- residual connection;
- LayerNorm;
- không FFN;
- không transformer stack nhiều layer;
- không RAD dual decoder.

Input:

```text
Q = proposition queries
K = patient memory
V = patient memory
```

Output:

```text
H_prop ∈ R^(B × J × D)
```

Mỗi proposition tạo một latent representation:

```text
h_ij ∈ R^D
```

Ở Open Baseline, `h_ij` **không được biến thành scalar proposition score**.

Không có:

```text
sigmoid proposition score
weak-label prediction
polarity transform
proposition evidence checklist
```

trên đường tạo diagnosis.

---

# 10. Pooling latent proposition representation

Sau cross-attention:

```text
H_prop ∈ R^(B × J × D)
```

Dùng **mean pooling đơn giản theo proposition dimension**:

```python
h_open = H_prop.mean(dim=1)
```

Shape:

```text
h_open ∈ R^(B × D)
```

Không dùng:

- learnable attention pooling;
- transformer pooling;
- disease-specific pooling;
- weighted proposition pooling;
- MLP pooling;
- flatten `J × D`;
- max pooling;
- label decoder.

Mục tiêu là giữ Open Baseline đơn giản để comparison với proposition bottleneck không bị nhiễu bởi classifier mạnh hơn.

---

# 11. Disease classifier

Classifier:

```python
nn.Linear(D, C)
```

Forward:

```text
h_open
   ↓
Linear(D → C)
   ↓
disease logits
```

Output:

```text
logits ∈ R^(B × C)
```

Không sigmoid trong model forward cho bài toán chính.

Training:

```python
loss = CrossEntropyLoss(logits, disease_index)
```

Evaluation / inference:

```python
probabilities = softmax(logits, dim=-1)
prediction = argmax(probabilities, dim=-1)
```

SkinCAP được xem là **single-label multiclass classification** trong baseline này.

Không dùng:

- BCE over 47 independent labels;
- per-class sigmoid;
- RAD label/guideline fusion;
- learnable fusion weight giữa hai prediction streams.

---

# 12. Loss

Open Baseline chỉ dùng diagnosis loss:

```text
L_open = CrossEntropyLoss
```

Không có:

- weak-label proposition BCE;
- PECL;
- GECL;
- ClipLoss;
- label-branch loss;
- auxiliary disease decoder loss;
- knowledge decoder loss;
- contrastive loss;
- calibration loss;
- proposition regularization.

Không tự thêm loss khác.

---

# 13. Thành phần RAD tuyệt đối không mang sang Open

Không dùng hoặc port sang Open:

```text
TQN_Model_fusion
dual transformer decoder
label decoder
guideline decoder
GECL
PECL
ClipLoss
RAD label/guideline score fusion
per-class fusion weights
RAD batch-position repeat logic
```

RAD gốc vẫn phải giữ nguyên trong repo để làm baseline độc lập.

Ưu tiên không sửa:

```text
main_rad.py
engine/train_rad.py
models/clip_tqn.py
factory/loss.py
```

---

# 14. Thành phần từ proposition branch được phép tái sử dụng

Có thể tái sử dụng:

```text
proposition/data/knowledge_base.py
```

để:

- load proposition KB;
- validate disease ordering;
- lấy `canonicalDescription`;
- giữ deterministic proposition order.

Có thể tái sử dụng hoặc tách logic từ:

```text
proposition/engine/pipeline.py
```

cho:

- tokenization;
- image token generation;
- text token generation;
- multimodal memory;
- padding mask;
- proposition query preparation.

Có thể tái sử dụng:

- dataset loaders;
- scheduler;
- common metric helpers;
- checkpoint helpers;
- seed utilities;
- artifact utility chung nếu không kéo theo logic proposition bottleneck.

Không tái sử dụng trực tiếp cho Open forward path:

```text
PropositionPathway
SharedScorer
DiseaseAggregator
PositiveCalibration
AuxiliaryLabelBranch
PECLLoss
checklist generation
```

---

# 15. Source file organization đề xuất

Ưu tiên tạo code riêng, ví dụ:

```text
main_open.py

open_baseline/
├── __init__.py
├── models/
│   ├── __init__.py
│   └── open_fusion.py
├── engine/
│   ├── __init__.py
│   ├── pipeline.py
│   └── trainer.py
└── tests/
    ├── __init__.py
    ├── test_open_fusion.py
    ├── test_open_pipeline.py
    └── test_open_training.py
```

Tên file có thể điều chỉnh nếu phù hợp style repo hơn.

Yêu cầu quan trọng:

> Open Baseline phải là implementation độc lập, không làm biến dạng code RAD hoặc code mô hình chính.

---

# 16. Model class gợi ý

Một model class tối thiểu nên tương đương:

```python
class OpenFusionModel(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_diseases: int,
        num_heads: int = 8,
    ):
        ...

    def forward(
        self,
        proposition_queries,
        patient_memory,
        memory_padding_mask=None,
    ):
        ...
        return logits
```

Logic:

```text
proposition_queries
        ↓
cross-attention(query, patient_memory)
        ↓
latent proposition contexts
        ↓
mean(dim=proposition)
        ↓
linear classifier
        ↓
disease logits
```

Nếu cần trả tensor debug:

```python
return {
    "logits": logits,
    "latent_proposition": h_prop,
    "pooled": h_open,
}
```

thì được phép.

Training prediction phải chỉ dùng `logits`.

---

# 17. Training loop

Training loop của Open phải:

- train end-to-end các thành phần được phép train;
- giữ proposition queries frozen;
- giữ đúng encoder freeze policy;
- dùng CrossEntropyLoss;
- chọn best epoch trên validation;
- không dùng test set để chọn epoch;
- giữ deterministic seed behavior;
- lưu checkpoint/resume theo style hiện tại của repo.

Không thêm early stopping mới nếu model chính không dùng.

Không thay đổi chỉ để làm Open tốt hơn:

- số epoch;
- scheduler;
- optimizer family;
- batch size;
- image resolution;
- data augmentation.

Các giá trị cụ thể phải lấy từ config/runtime arguments.

---

# 18. Fair-comparison constraints

Open và Main về sau phải có thể chạy với cùng:

```text
train split
validation split
test split
image preprocessing
text preprocessing
disease-name masking
image encoder family
text encoder family
embedding dimension
cross-attention type
optimizer family
scheduler
epoch budget
random seeds
model-selection protocol
evaluation metrics
```

Khác biệt chủ đích chính:

```text
MAIN:
cross-attention
→ proposition scalar evidence
→ hard bottleneck
→ disease classifier

OPEN:
cross-attention
→ latent proposition representations
→ mean pooling
→ disease classifier
```

Agent không được thêm cải tiến giúp Open có lợi thế ngoài khác biệt này.

---

# 19. Metrics support

Source code Open phải hỗ trợ xuất đủ prediction để notebook evaluation sau này tính:

```text
Top-1 Accuracy
Top-2 Accuracy
Top-3 Accuracy
Macro-F1
Balanced Accuracy
MRR@k
Macro-MRR@k
```

Không cần agent triển khai thống kê Khối C đầy đủ trong đợt này nếu metric helper chung của repo đã có.

Điều bắt buộc:

- logits đúng shape;
- probabilities softmax đúng;
- predicted class đúng;
- ground-truth disease index đúng;
- prediction ordering deterministic.

---

# 20. Artifact API ở mức source code

Agent chỉ cần đảm bảo source code có khả năng lưu các object chuẩn của một run:

```text
checkpoint
training history
validation predictions
test predictions
final metrics
run configuration
```

Không hard-code location.

Không hard-code:

```text
/content/drive
MyDrive
Cao học
K34_MAX
K34_EVAL
```

Không tự tạo notebook.

Không tự quyết định folder Google Drive.

Path phải được truyền từ argument/config khi chạy.

---

# 21. Những artifact không cần ở Open

Không cần tạo:

```text
clinical proposition checklist
signed contribution table
exact logit reconstruction
proposition evidence JSON
weak-label evaluation
attention explanation viewer
case viewer
PECL artifacts
Platt calibration artifacts
```

Open là performance baseline, không phải explainability model.

Attention tensor có thể trả ở debug mode nếu cần kiểm tra model, nhưng không cần xây explanation pipeline.

---

# 22. Required tests

## 22.1. Shape test

Với:

```text
Q:      (J, D)
memory: (B, L, D)
```

phải cho:

```text
latent proposition: (B, J, D)
pooled:             (B, D)
logits:             (B, C)
```

## 22.2. Padding mask test

Text PAD tokens không được nhận attention.

Image tokens vẫn valid.

## 22.3. Query freeze test

Sau backward:

```text
proposition_queries.grad is None
```

hoặc query được lưu dưới dạng frozen buffer/tensor không trainable.

## 22.4. Encoder freeze test

Kiểm tra:

- ResNet50 backbone frozen;
- image projection trainable;
- ClinicalBERT blocks 1–10 frozen;
- blocks 11–12 trainable.

## 22.5. Cross-attention configuration test

Kiểm tra:

```text
num_heads == 8
number of cross-attention layers == 1
```

và không có FFN block không được yêu cầu.

## 22.6. No-bottleneck test

Open forward graph không được tạo hoặc sử dụng:

```text
scalar proposition scores
sigmoid proposition support
polarity transformation
DiseaseAggregator
PositiveCalibration
```

trước disease classifier.

## 22.7. Classifier test

Classifier cuối phải là:

```text
Linear(D, C)
```

trên pooled latent representation.

## 22.8. Loss test

Training objective chính phải là:

```python
torch.nn.CrossEntropyLoss
```

Không BCE/sigmoid classification loss.

## 22.9. Disease-name masking integration test

Nếu masking utility có thể test độc lập:

- caption chứa disease name;
- sau preprocessing disease name phải được mask đúng như Main.

Không viết masking rule riêng cho Open.

## 22.10. Backward pass smoke test

Một synthetic batch phải:

- forward được;
- loss hữu hạn;
- backward được;
- classifier có gradient;
- cross-attention có gradient;
- phần encoder được phép train có gradient;
- frozen parts không có gradient.

---

# 23. Không tự ý làm

Coding agent không được:

- đổi proposition KB;
- đổi `canonicalDescription`;
- thêm disease name vào query;
- thêm trainable proposition embedding;
- thêm MLP classifier sâu;
- thêm self-attention giữa propositions;
- thêm second cross-attention layer;
- thêm transformer encoder trên proposition outputs;
- thêm learnable pooling;
- thêm auxiliary loss;
- thêm data augmentation mới;
- thay backbone;
- thay tokenizer;
- thay metric definition;
- thay split;
- sửa code model chính để làm Open chạy;
- sửa RAD baseline theo hướng breaking change.

Nếu thấy cần một thay đổi không có trong tài liệu:

> Không tự triển khai. Ghi rõ vào handoff dưới mục `Open questions`.

---

# 24. Handoff bắt buộc sau khi coding

Agent phải báo cáo:

## 24.1. Files changed

```text
added:
modified:
deleted:
```

## 24.2. Architecture summary

Xác nhận shape:

```text
proposition query:
patient image tokens:
patient text tokens:
patient memory:
cross-attention output:
pooled representation:
disease logits:
```

## 24.3. Trainable/frozen summary

```text
frozen:
trainable:
```

và số parameter tương ứng nếu dễ lấy.

## 24.4. Loss

Xác nhận:

```text
CrossEntropyLoss only
```

cho diagnosis path.

## 24.5. Tests

```text
tests run:
tests passed:
tests failed:
```

Nếu test fail không được giấu.

## 24.6. Deviations

Nếu implementation khác tài liệu:

```text
Deviation:
Reason:
Impact:
```

---

# 25. Definition of Done

Open Baseline chỉ được xem là hoàn tất khi:

- source code độc lập với RAD baseline;
- proposition knowledge vẫn được sử dụng làm query;
- disease-name masking đồng nhất Main;
- patient memory là concat image tokens + text tokens;
- cross-attention giống loại dùng trong Main final;
- proposition queries frozen;
- không có scalar proposition bottleneck;
- latent proposition contexts được mean-pool;
- classifier là Linear(D→C);
- CrossEntropyLoss được dùng cho single-label diagnosis;
- không GECL/PECL/ClipLoss/label decoder/knowledge decoder;
- freeze policy encoder đúng Main;
- unit tests pass;
- code không hard-code Google Drive/Colab paths;
- agent bàn giao rõ files changed và deviations.

---

# 26. Câu mô tả chuẩn của Open Baseline

Có thể dùng câu này trong comment/docstring:

> **K34 Open Baseline is a knowledge-guided multimodal fusion model that uses frozen clinical proposition embeddings as queries over concatenated image and text patient representations. Unlike the proposed model, it does not compress proposition-conditioned latent representations into scalar evidence scores before diagnosis. Instead, the latent proposition representations are directly pooled and classified into disease logits.**

Phiên bản ngắn:

> **Same knowledge guidance, no proposition bottleneck.**

---

# 27. Boundary của baseline

Open Baseline không nhằm:

- giải thích proposition contribution;
- tạo clinical checklist;
- chứng minh evidence semantics;
- cạnh tranh kiến trúc tối ưu nhất;
- tái hiện toàn bộ RAD.

Nó chỉ nhằm tạo một đối chứng sạch cho câu hỏi:

> **Nếu giữ knowledge-guided proposition querying nhưng bỏ hard proposition bottleneck, diagnostic performance thay đổi bao nhiêu?**

Đó là mục tiêu duy nhất của implementation này.

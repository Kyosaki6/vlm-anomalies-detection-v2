# Research Goal — Multimodal RAG & GraphRAG Video Anomaly Detection and Incident Response

**Date:** 2026-12-07
**Source:** Derived from the target system architecture diagram (`Data: Video/image + label text` → `SigLIP 2` → `Embedding` + `Graph RAG` → `RAG: Vision/language embedding` → `Event nào trong quá khứ và các xử lý là gì`).

---

## 1. Pipeline Diagram (Transcribed from Target Architecture)

```mermaid
flowchart LR
    A["Data: Video/Image + Label Text"] -->|"SigLIP 2"| B["Embedding Store\n(Multimodal Vector DB)"]
    C["Historical Events & Knowledge\n- Sự kiện 1\n- Sự kiện 2\n- Sự kiện 3\n..."] -->|"GraphRAG"| D["RAG: Vision / Language\nEmbedding Fusion & Reasoning"]
    B --> D
    E["Live Input:\nImage / Stream Video"] -->|"SigLIP 2 → Query"| D
    D --> F["Output:\nEvent nào trong quá khứ\nvà các xử lý là gì\n(Matched Past Event + Handling SOP)"]
```

---

## 2. Research Goal (English)

**Core Objective:**
Build an end-to-end **Multimodal Retrieval-Augmented (RAG) and GraphRAG Video Anomaly Detection & Incident Response system** powered by **SigLIP 2** embeddings that:

1. **Encodes historical surveillance knowledge** (`Video/Image + Label Text`) into a unified vision-language embedding space using **SigLIP 2**, storing both visual patterns and semantic event descriptions.
2. **Structures past events and operational response knowledge** (`Sự kiện 1, Sự kiện 2, Sự kiện 3, ...`) into an interconnected **Knowledge Graph (GraphRAG)** capturing event taxonomies, visual cues, temporal/causal escalations, co-occurrences, and standard operating procedures (SOPs).
3. **Processes live images or streaming video** (`Image / Stream Video`) through **SigLIP 2** to generate real-time multimodal queries.
4. **Performs Vision-Language RAG + GraphRAG reasoning** to jointly:
   - **Detect and localize anomalies** in streaming surveillance video with high accuracy (target: **> 0.80 frame-level micro-AUC** on the UCF-Crime 290-video test benchmark, up from the 0.7300 Tier-1 / 0.6790 Tier-2 baseline),
   - **Retrieve and ground the current incident against historical precedent** (*"Which past event does this match?"*), and
   - **Recommend actionable, context-aware handling procedures** (*"What are the response steps, responders, severity, and escalation protocols?"*).

---

## 3. Mục tiêu Nghiên cứu (Tiếng Việt — dùng cho Báo cáo & Bảo vệ)

**Mục tiêu cốt lõi:**
Xây dựng hệ thống **Phát hiện Bất thường Video và Đề xuất Quy trình Xử lý Sự cố** dựa trên **Multimodal RAG (Vision-Language Embedding)** kết hợp **GraphRAG** sử dụng không gian biểu diễn thống nhất của **SigLIP 2**, hướng tới 4 nhiệm vụ liên kết chặt chẽ:

1. **Biểu diễn tri thức đa phương thức từ dữ liệu quá khứ:** Mã hóa dữ liệu video/ảnh giám sát kèm nhãn mô tả văn bản (`Video/Image + Label Text`) thông qua **SigLIP 2** để xây dựng kho vector đa phương thức (`Embedding Store`).
2. **Đồ thị hóa tri thức sự kiện và quy trình xử lý (GraphRAG):** Tổ chức danh mục các sự kiện đã biết (`Sự kiện 1, Sự kiện 2, Sự kiện 3, ...`), dấu hiệu nhận diện thị giác, quan hệ leo thang/đồng xuất hiện và quy trình ứng phó chuẩn (SOP) dưới dạng đồ thị tri thức.
3. **Truy vấn thời gian thực trên ảnh/luồng video (`Image / Stream Video`):** Chuyển đổi luồng video giám sát đầu vào thành vector truy vấn (`SigLIP 2 → Query`) để so khớp với cả kho vector đa phương thức lẫn đồ thị tri thức.
4. **Suy luận đa phương thức và phản hồi có căn cứ:** Trả lời chính xác câu hỏi nghiệp vụ cốt lõi: ***"Sự kiện đang xảy ra tương ứng với sự kiện nào trong quá khứ, và các bước xử lý là gì?"*** — đồng thời nâng cao vượt bậc độ chính xác phát hiện bất thường lên mức **AUC > 0.80** trên bộ kiểm thử chuẩn UCF-Crime (290 video) và duy trì tỷ lệ cảnh báo giả (FA/giờ) thấp.

---

## 4. Mapping Diagram Components to Concrete System Modules

| Diagram Component | Research Role | Target Technical Implementation |
|---|---|---|
| `Data: Video/image + label text` | Historical labeled surveillance corpus | UCF-Crime train split (1,610 videos, strictly disjoint from 290 test) + clean mined anomaly key-snippets + VLM/human text descriptions |
| `Siglip2` | Unified vision-language encoder | `google/siglip2-so400m-patch14-384` (upgraded from `base-384`) + temporal snippet aggregation & scene-background debiasing |
| `Embedding` | Multimodal vector knowledge base | Dual-polarity FAISS/NumPy index (clean abnormal event prototypes + diverse normal prototypes, visual + text embeddings) |
| `Sự kiện 1, 2, 3...` → `Graph RAG` | Structured event & SOP knowledge graph | NetworkX / Neo4j-style Event-Precedent & SOP Graph (`EventType`, `PastEvent`, `VisualCue`, `HandlingProcedure`, `Context`) with multi-hop retrieval |
| `IMAGE/ Stream video` → `siglip --> Query` | Live / offline query encoding | Sliding-window stream buffer (2 fps, temporal snippet encoding + online scene debiasing) |
| `RAG: Vision/language embedding` | Multimodal retrieval + anomaly scoring + VLM reasoning | Temporal MIL / Contrastive k-NN RAG scorer + GraphRAG-grounded Qwen3-VL-8B soft verification & calibrated score fusion |
| `Event nào trong quá khứ và các xử lý là gì` | Grounded incident report & SOP dispatch | Structured JSON + Streamlit Dashboard showing matched past events, anomaly score timeline, event type, severity, responders, and step-by-step handling SOP |

---

## 5. Success Criteria

| Metric | Previous Baseline (Submitted) | Target (New System) | Stretch Target |
|---|---|---|---|
| **UCF-Crime 290 Micro-AUC (Frame-level)** | 0.7300 (Tier 1) / 0.6790 (Tier 2) | **≥ 0.8000** | **0.8500 – 0.8800** |
| **Tier-2 / RAG Fusion Delta** | -0.0510 (hurt AUC) | **≥ +0.0050** (strictly positive or non-degrading) | **≥ +0.0200** |
| **False Alarms / Hour (Normal test videos)** | 20.64 (Tier 1) → 0.17 (Tier 2) | **< 1.0 FA/hr** at high recall | **< 0.5 FA/hr** |
| **Incident Recall** | 51.9% (Tier 1) → 39.7% (Tier 2) | **≥ 70%** | **≥ 80%** |
| **Past-Event Retrieval Accuracy (Top-3 class match)** | Not measured (LoRA RAFT failed at 6.3%) | **≥ 75%** | **≥ 85%** |
| **Handling / SOP Groundedness** | Static YAML lookup only | **100% schema-valid GraphRAG SOP trace** | Context-aware multi-hop escalation |

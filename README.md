# Product Review Intelligence

A multi-agent AI system that takes a free-form product review and returns a
structured analytical report combining sentiment classification, key-theme
extraction, a concise summary, and competitive market context.

**Course:** ESIN IA S8 — UIR Integrated Project  
**Authors:** Mohamed Anouar Faress · Mohammed Yassine Ben Meziane · Imad Eddine El Khorassani · Anys Louzal

---

## How it works

```
Review text → Guardrail → Sentiment Agent (BERT) → [HITL checkpoint]
           → Market Agent (web search) → Report Agent → JSON report
```

1. **SentimentAgent** — classifies the review as positive / neutral / negative using a fine-tuned BERT model (86.2 % accuracy on Amazon Reviews).
2. **MarketAgent** — searches DuckDuckGo for competitive context around the product.
3. **ReportAgent** — synthesises both into a structured JSON report.
4. A **human-in-the-loop checkpoint** fires after sentiment: you approve or reject before the pipeline continues.

All agent actions are logged to `logs/run_log.json` with UTC timestamps.

---

## Project layout

```
product-review-intelligence-s8/
├── agents/
│   ├── orchestrator.py        # analyze_review() — main entry point
│   ├── sentiment_agent.py
│   └── market_agent.py
├── tools/
│   ├── sentiment_tool.py      # fine-tuned BERT wrapped as CrewAI tool
│   ├── search_tool.py         # DuckDuckGo web search tool
│   └── guardrails.py          # input validation (3–1000 words)
├── models/
│   └── bert_sentiment/        # fine-tuned BERT checkpoint
│       ├── config.json
│       ├── tokenizer.json
│       ├── vocab.txt
│       ├── metrics.json       # accuracy: 0.862 · F1: 0.859
│       └── model.safetensors  # model weights (download separately, see §3)
├── data/
│   └── download_dataset.py    # downloads 5 000 All_Beauty reviews to CSV
├── notebooks/
│   ├── bert_finetuning.ipynb  # BERT fine-tuning on 10 000 Amazon reviews
│   └── eda.ipynb              # exploratory data analysis
├── tests/
│   └── test_edge_cases.py     # 6 adversarial edge-case tests (pytest)
├── logs/
│   └── run_log.json           # created on first run
├── docs/
│   ├── report.pdf             # final report (12 pages)
│   ├── deep_learning_ppt.pptx # defense slides
│   └── architecture.md        # architecture document
├── config.py
├── main.py                    # demo: runs 3 reviews + 3 edge cases
├── requirements.txt
└── .env.example
```

---

## 1. Requirements

- Python **3.10+**
- An **OpenAI API key** (GPT-4o-mini) — [get one here](https://platform.openai.com/api-keys)
- The trained **BERT model weights** (see §3 below)

---

## 2. Setup

```bash
# 1) Clone the repo
git clone https://github.com/ImadEddineELkh/product-review-intelligence-s8.git
cd product-review-intelligence-s8

# 2) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt

# 4) Create a .env file at the repo root
cp .env.example .env
# then edit .env and add your key:
# OPENAI_API_KEY=sk-...
```

---

## 3. Download the BERT model weights

The model weights file (`model.safetensors`, ~440 MB) is too large for GitHub.
Download it and place it in `models/bert_sentiment/`:

```bash
pip install gdown
gdown 1fmjdGYPiOECx6aCosFzTeU0OSKNdOOCG -O models/bert_sentiment/model.safetensors
```

Or download manually from [this link](https://drive.google.com/file/d/1fmjdGYPiOECx6aCosFzTeU0OSKNdOOCG/view?usp=sharing) and place the file in `models/bert_sentiment/`.

> **To retrain from scratch:** open `notebooks/bert_finetuning.ipynb` on Google Colab
> (free T4 GPU, ~10 min), run all cells, then download `models/bert_sentiment/` at the end.

---

## 4. Run the demo

```bash
python main.py
```

Runs the full pipeline on 3 product reviews (positive / negative / mixed) then
3 edge cases. The HITL checkpoint will prompt you after each sentiment
classification — type `y` to approve or `n` to reject.

Expected output shape per review:

```json
{
  "sentiment": "positive",
  "confidence": 0.97,
  "key_themes": ["hydration", "scent", "value"],
  "summary": "A well-liked moisturizer praised for lasting hydration.",
  "market_context": "Competing products include ..."
}
```

---

## 5. Run the edge-case tests

```bash
pytest tests/test_edge_cases.py -v
```

Tests 6 adversarial inputs (empty string, 600-word lorem ipsum, French text,
offensive content, numbers only, single word). Expected result: **6 / 6 PASS**.

---

## 6. Download the dataset

```bash
python data/download_dataset.py
```

Downloads the first 5 000 rows of `McAuley-Lab/Amazon-Reviews-2023`
(`All_Beauty` category) to `data/reviews.csv`.

---

## 7. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `OPENAI_API_KEY is not set` | Add your key to `.env` at the repo root |
| `OSError: Can't load model weights` | Download `model.safetensors` (see §3) |
| `RateLimitError` from OpenAI | Free-tier quota hit — wait and retry |
| DuckDuckGo returns no results | Transient scraping block — retry in a few seconds |
| `pytest` imports fail | Make sure `.venv` is activated and `pip install -r requirements.txt` was run |

# Running the live demo (Task 6)

## Once, before the presentation

```bash
git clone https://github.com/E-chaoss/saudiintent-ai.git
cd saudiintent-ai
python -m venv .venv
.venv\Scripts\activate              # macOS / Linux: source .venv/bin/activate
pip install -r requirements-app.txt
pip install -r requirements-marbert.txt   # for MARBERTv2
copy .env.example .env              # macOS / Linux: cp .env.example .env
```

1. Download `marbert-sim-best` from the team Google Drive and put its files in `models/marbert/best/`
   (the folder must contain `config.json`).
2. Optional: put `LLM_API_KEY` in `.env` to show GPT-4o mini too.
3. Optional: `python src/baselines/tfidf_lr.py --mode train` to show TF-IDF + LR too.
4. Check the system: `python app/system_test.py --model marbert`

## On the day

```bash
python app/app.py
```

Open http://127.0.0.1:7860. Click an example, or type a message, then press «صنّف الرسالة».
Start the app **before** the presentation: the first message loads the model (a few seconds).

## Suggested demo script (2 minutes)

1. One message in each style: MSA, Saudi dialect, spelling mistakes, code-switching.
2. A hard pair: «ابي فلوسي ترجع» (get_refund) vs «وش صار على فلوسي؟» (track_refund).
3. An empty message: the app shows a warning instead of crashing.
4. Switch the model to TF-IDF + LR on the same message to show why the team chose a stronger model.

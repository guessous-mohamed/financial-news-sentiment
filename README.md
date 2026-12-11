# Financial News Sentiment and Stock Returns

**Can a deep learning model read financial news the way an investor does, and does its sentiment line up with stock returns?**

I trained models to classify sentences from financial news as negative, neutral or positive *for investors*, then applied the best model to 7,282 real headlines about US stocks and compared its sentiment with daily returns.

Generic sentiment tools often misread finance: "Company X cuts its debt by 20%" sounds negative to a general model but is good news for an investor. That is why this project fine-tunes on finance-labelled data.

## Results

| Model | Test macro-F1 |
| --- | --- |
| LSTM trained from scratch | 0.64 to 0.66 |
| DistilBERT, frozen (feature extraction) | 0.68 |
| DistilBERT, fine-tuned | **0.86** |
| FinBERT, fine-tuned (picked on validation) | 0.83 |

![Macro-F1 by experiment](images/macro_f1_by_experiment.png)

- **Transfer learning made the biggest difference.** Fine-tuned transformers beat the LSTM by about 20 points of macro-F1. Unfreezing all layers added about 17 points over feature extraction.
- **The model rarely gets the direction wrong.** Only 6 of 726 test sentences were confused between positive and negative. Most errors are about how strong the news is, and are concentrated in sentences where human annotators also disagreed (96.5% accuracy when all annotators agreed vs. 65.6% when only half did).

### Sentiment and stock returns

![Returns by sentiment](images/returns_by_sentiment.png)

Applied to headlines for JPM, INTC, HD, DIS and CSCO (April 2018 to June 2020):

- **Same day:** stocks returned +0.57% on positive-news days vs. −0.82% on negative-news days, a 1.39 percentage-point gap (Welch t = 3.98, p < 0.001).
- **Next day:** no significant link (p = 0.48), consistent with public news being priced in the same day.
- **Trading rule:** a long-positive / short-negative strategy lost money (Sharpe −0.80 vs. 0.51 for buy-and-hold, before costs). The sentiment explains market reactions but does not predict them.

## Method

1. **Data:** [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014), about 4,800 sentences labelled by annotators with a finance background. Stratified 70/15/15 split; macro-F1 as the main metric because classes are imbalanced (59% neutral).
2. **Models (PyTorch):** an LSTM from scratch, DistilBERT frozen and fine-tuned, FinBERT fine-tuned, plus experiments on learning rate, class weights and training only on high-agreement labels.
3. **Application:** headlines from the [Daily Financial News for 6000+ Stocks](https://huggingface.co/datasets/ashraq/financial-news) dataset, prices from Yahoo Finance via `yfinance`, and Welch t-tests on same-day and next-day returns.

## How to run

Open `financial_news_sentiment.ipynb` in Google Colab, select a T4 GPU (Runtime → Change runtime type), then Runtime → Run all. All data downloads automatically; a full run takes about 20 minutes.

**Stack:** Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas, SciPy, matplotlib, seaborn, yfinance.

## Limitations

- Headlines carry a date but no time, so some describe a price move that already happened; part of the same-day link is news reporting the move rather than causing it.
- Results come from one training run per model; differences of 1 to 2 points are within noise.

---
*Individual project for MGSC 673 (Introduction to AI and Deep Learning), McGill MMA, Fall 2026. Datasets are linked, not redistributed, to respect their licenses.*

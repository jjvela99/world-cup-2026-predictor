# ⚽ World Cup 2026 Predictor & Simulator

A machine learning model that simulates the complete FIFA World Cup 2026 tournament using historical match data, ELO ratings, and the official FIFA bracket.

## 🚀 Live Demo
[🚀 Live Demo](https://worldcup2026-jj.streamlit.app)

## 📊 Model Performance
- **Algorithm:** Gradient Boosting Classifier
- **Accuracy:** 60.75% (vs 33% random baseline)
- **Training data:** ~14,000 competitive international matches (2000–2025)

## ⚙️ Features Used
- ELO ratings (historical, per match)
- Win rate weighted by opponent quality
- Goals scored / conceded averages
- FIFA ranking points (April 2026)
- Neutral ground flag

## 🏆 What It Does
- Simulates the full group stage (12 groups, 48 teams)
- Applies the official FIFA 2026 bracket for the knockout rounds
- Runs Monte Carlo simulations (up to 2,000) to calculate win probabilities
- Shows which teams are most likely to win the World Cup

## 📁 Data Sources
- [International Football Results 1872–2025](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) — Kaggle
- [International Football ELO Ratings](https://www.kaggle.com/datasets/saifalnimri/international-football-elo-ratings) — Kaggle
- FIFA World Ranking — April 2026

## 🛠️ Tech Stack
- Python, Pandas, Scikit-learn, Streamlit
- Gradient Boosting Classifier
- ELO rating system

## 📦 Run Locally
```bash
pip install -r requirements.txt
# Add results.csv and eloratings.csv to /data folder
python modelo.py
streamlit run app.py
```

## 👤 Author
Juan Jose Vela — [GitHub](https://github.com/jjvela99)

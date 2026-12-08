# 🏝️ AI-Powered Travel Recommendation System

An intelligent travel recommendation application that helps users discover destinations across India based on their travel preferences. It combines semantic search, machine learning-based ranking, real-time weather information, and AI-generated travel itineraries.

**Live Demo:** [Try the application on Hugging Face Spaces](https://huggingface.co/spaces/Radics/holiday-destination-recommendation-engine)

## ✨ Features

- **Semantic Search:** Understands natural-language travel queries using Sentence Transformers.
- **ML-Based Ranking:** Uses XGBoost Learning-to-Rank to rerank destination recommendations.
- **Preference-Aware Recommendations:** Considers destination, state, budget, travel category, ratings, and popularity.
- **AI Itinerary Generation:** Generates personalized day-wise travel plans using Google's Gemini API.
- **Weather Integration:** Retrieves destination weather information using the OpenWeather API.
- **Data Preprocessing:** Cleans destination records and prepares training data automatically.
- **Interactive Dashboard:** Provides a Streamlit interface for exploring recommendations and travel information.

## 🧠 Technical Architecture

1. **Data Cleaning:** Standardizes destination records, handles missing values, and consolidates duplicate destinations.
2. **Semantic Retrieval:** Sentence Transformers (`all-MiniLM-L6-v2`) generates embeddings to identify relevant destinations.
3. **Feature Engineering:** Combines semantic similarity with budget, state, category, rating, and popularity features.
4. **Learning-to-Rank:** XGBoost Ranker (`rank:pairwise`) reranks candidate destinations.
5. **AI Itinerary Generation:** Gemini generates personalized travel itineraries.
6. **Weather Integration:** OpenWeather API provides destination weather information.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| Machine Learning | XGBoost |
| NLP | Sentence Transformers |
| Generative AI | Google Gemini API |
| APIs | OpenWeather API |
| Data Processing | Pandas, NumPy |
| Deployment | Docker, Hugging Face Spaces |

## 📂 Project Structure

```text
├── app.py
├── clean_dataset.py
├── build_training_data.py
├── train_ranker.py
├── ranking_model.py
├── recommendation_engine.py
├── itinerary_generator.py
├── holiday_destination_india_dataset.csv
├── requirements.txt
├── Dockerfile
└── README.md
```

## ⚙️ Setup and Installation

Clone the repository:

```bash
git clone https://github.com/Radhikajoshi12/Holiday_Destination_Recommendation_System_using_machine_learning.git
cd Holiday_Destination_Recommendation_System_using_machine_learning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the following API keys as environment variables:

- `GEMINI_API_KEY`
- `OPENWEATHER_API_KEY`

Run the data preparation and model training pipeline:

```bash
python clean_dataset.py
python build_training_data.py
python train_ranker.py
```

Launch the application:

```bash
streamlit run app.py
```

## 🐳 Docker Deployment

The project includes a Dockerfile that automates the startup pipeline:

1. Dataset cleaning
2. Training data generation
3. XGBoost ranker training
4. Streamlit application launch

The application is deployed on Hugging Face Spaces using Docker.

## 📊 Dataset

The project uses an Indian holiday destination dataset containing destination information such as:

- Destination name and state
- Travel category
- Budget
- Ratings
- Popularity score
- Average cost
- Best time to visit

The data preparation pipeline creates a cleaned dataset for recommendation and ranking.

## 🔐 Environment Variables

API credentials are configured through environment variables and should never be committed to the repository.

## 👩‍💻 Author

**Radhika Joshi**

[GitHub](https://github.com/Radhikajoshi12) · [Hugging Face Demo](https://huggingface.co/spaces/Radics/holiday-destination-recommendation-engine)

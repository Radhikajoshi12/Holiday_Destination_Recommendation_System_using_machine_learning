# 🏝️ Holiday Destination Recommendation System using Machine Learning
This is a Streamlit web app that recommends top holiday destinations in India based on user preferences like state, number of adults, and children. It uses Machine Learning models (K-Nearest Neighbors and Random Forest) to analyze destination data and provide personalized suggestions.



## 📂 Dataset
**File**: 'holiday_destination_india_dataset.csv'


**Fields include**: destinationname, state, numberofadults, numberofchildren, rating, budget, type, besttimetovisit, averagecost, popularityscore, and more.



## ⚙️ Features

🔍**Filter destinations based on**:
1. Selected Indian state
2. Number of adults and children
3. Uses KNN and Random Forest for training and evaluation
4. Displays top 10 matching destinations with key details
5. Custom styled interface with HTML/CSS embedded in Streamlit


## 🧠 Machine Learning Models Used
1. K-Nearest Neighbors (KNN)


   n_neighbors = 5
3. Random Forest Classifier


   n_estimators = 100

Both models are trained to predict the Indian state based on destination features.


## 🖥️ How to Run the Project
Make sure Streamlit is installed. Then run the following command in your terminal:

```bash
streamlit run final_project_done.py







import streamlit as st
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Read dataset
data = pd.read_csv("holiday_destination_india_dataset.csv")
data.columns = data.columns.str.strip().str.lower()

# Create a DataFrame
df = pd.DataFrame(data)

# Feature and Target columns
target_column = 'state'  
features = df.drop(columns=['destinationname', 'recordid', 'gender', 'budget', 'type', 'besttimetovisit', 'country', 'state'])

target = df[target_column]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# Train KNN Model
k_value = 5  # Keep this static
knn_model = KNeighborsClassifier(n_neighbors=k_value)
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)

# Train Random Forest Model
n_estimators = 100 
rf_model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# Feature columns that were used during training
input_columns = X_train.columns

# Custom CSS for better aesthetics
st.markdown("""
    <style>
        body {
            background-color: #f8f9fa;
            font-family: 'Arial', sans-serif;
        }
        .stTextInput, .stNumberInput {
            border-radius: 8px;
            border: 1px solid #ccc;
        }
        .stMarkdown {
            background: linear-gradient(135deg, #007bff, #00c6ff);
            color: white;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 3px 3px 10px rgba(0,0,0,0.1);
            font-size: 16px;
            margin-bottom: 10px;
        }
        .destination-card {
            background: white;
            color: black;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 3px 3px 10px rgba(0,0,0,0.1);
            margin-bottom: 10px;
        }
        .destination-card h3 {
            color: #007bff;
            margin-bottom: 5px;
        }
        .destination-card p {
            margin: 3px 0;
            font-size: 14px;
        }
    </style>
""", unsafe_allow_html=True)

# User inputs
st.title("🏝️ Holiday Destination Recommendation")

user_input_state = st.text_input("Enter a state name (e.g., Karnataka, Goa):", "")
num_adults = st.number_input("Enter number of adults:", min_value=1, step=1, value=None, format="%d")
num_children = st.number_input("Enter number of children:", min_value=0, step=1, value=None, format="%d")

# Ensure all inputs are provided before displaying output
if not user_input_state or num_adults is None or num_children is None:
    st.write("ℹ️ **Please enter all details to get recommendations.**")
else:
    # Filter the data based on state input
    filtered_df = df[df['state'].str.contains(user_input_state, case=False)]
    
    if filtered_df.empty:
        st.warning(f"⚠️ No destinations found for the state: **{user_input_state}**.")
    else:
        # Filter based on number of people
        filtered_df = filtered_df[
            (filtered_df['numberofadults'] >= num_adults) & 
            (filtered_df['numberofchildren'] >= num_children)
        ]
        
        if filtered_df.empty:
            st.warning("⚠️ No destinations match your group size requirements.")
        else:
            # Remove duplicates and limit results
            top_destinations = filtered_df.drop_duplicates(subset=['destinationname']).head(10)

            st.write(f"### 🌍 Top Destinations in {user_input_state}:")

            for _, row in top_destinations.iterrows():
                st.markdown(f"""
                <div class='destination-card'>
                    <h3> {row['destinationname']}</h3>
                    <p><strong> Best Time to Visit:</strong> {row['besttimetovisit']}</p>
                    <p><strong> Type:</strong> {row['type']}</p>
                    <p><strong> Budget:</strong> {row['budget']}</p>
                    <p><strong> Rating:</strong> {row['rating']}</p>
                    <p><strong> Popularity Score:</strong> {row['popularityscore']}</p>
                    <p><strong> Average Cost:</strong> {row['averagecost']}</p>
                    <p><strong> No. of Visitors:</strong> {row['no.of visitors']}</p>
                </div>
                """, unsafe_allow_html=True)

# knn_pred = knn_model.predict(X_test)
# knn_acc = accuracy_score(y_test, knn_pred)
# st.write(f"**KNN Accuracy:** {knn_acc:%}")

# rf_pred = rf_model.predict(X_test)
# rf_acc = accuracy_score(y_test, rf_pred)
# st.write(f"**Random Forest Accuracy:** {rf_acc:%}")

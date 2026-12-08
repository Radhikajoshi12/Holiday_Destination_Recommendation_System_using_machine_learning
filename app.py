import os

import pandas as pd
import requests
import streamlit as st

from recommendation_engine import get_recommendations
from itinerary_generator import generate_itinerary


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Smart Travel Planner",
    page_icon="✈️",
    layout="wide"
)


# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "itinerary_results" not in st.session_state:
    st.session_state.itinerary_results = {}

if "last_query" not in st.session_state:
    st.session_state.last_query = ""


# --------------------------------------------------
# 3. API KEY MANAGEMENT
# --------------------------------------------------

def get_api_key(key_name):
    """Read API keys from environment variables or Streamlit secrets."""

    api_key = os.getenv(key_name)

    if api_key:
        return api_key

    try:
        return st.secrets.get(key_name)
    except Exception:
        return None


# --------------------------------------------------
# 4. WEATHER SERVICE
# --------------------------------------------------

@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(city):
    """Fetch current weather information for a destination."""

    api_key = get_api_key("OPENWEATHER_API_KEY")

    if not api_key:
        return "Weather service is not configured."

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={
                "q": city,
                "appid": api_key,
                "units": "metric"
            },
            timeout=8
        )

        response.raise_for_status()
        data = response.json()

        temperature = data["main"]["temp"]
        description = data["weather"][0]["description"].title()

        return f"{temperature}°C | {description}"

    except requests.exceptions.Timeout:
        return "Weather request timed out."

    except requests.exceptions.HTTPError:
        return "Weather information unavailable for this destination."

    except (KeyError, IndexError, ValueError):
        return "Unable to process weather information."

    except requests.exceptions.RequestException:
        return "Unable to connect to the weather service."


# --------------------------------------------------
# 5. APPLICATION HEADER
# --------------------------------------------------

st.title("✈️ AI Smart Travel Planner")

st.caption(
    "Discover destinations through semantic search, "
    "personalized ranking, real-time weather and AI-generated itineraries."
)

st.markdown("---")


# --------------------------------------------------
# 6. TRAVEL INPUT SECTION
# --------------------------------------------------

col_input, col_display = st.columns([1, 2])

with col_input:

    st.subheader("🧭 Travel Preferences")

    with st.form("travel_search_form"):

        query = st.text_area(
            "Describe your ideal vacation",
            placeholder=(
                "Example: Peaceful hill stations in Himachal Pradesh "
                "with affordable accommodation"
            ),
            height=120
        )

        days = st.slider(
            "Trip duration (days)",
            min_value=1,
            max_value=10,
            value=3
        )

        submit_btn = st.form_submit_button(
            "🔍 Find Destinations",
            use_container_width=True
        )


    if submit_btn:

        if not query.strip():
            st.warning("Please describe your travel preferences.")

        else:

            try:
                with st.spinner("Finding destinations that match your preferences..."):

                    recommendations = get_recommendations(
                        user_query=query,
                        top_n=5
                    )

                    st.session_state.recommendations = recommendations
                    st.session_state.last_query = query
                    st.session_state.itinerary_results = {}

                if recommendations.empty:
                    st.warning("No matching destinations were found.")

                else:
                    st.success(
                        f"Found {len(recommendations)} recommended destinations!"
                    )

            except Exception as error:
                st.session_state.recommendations = None

                st.error(
                    "Unable to generate recommendations. "
                    "Please check the application logs."
                )

                st.exception(error)


# --------------------------------------------------
# 7. RECOMMENDATION RESULTS
# --------------------------------------------------

with col_display:

    if st.session_state.recommendations is not None:

        recommendations = st.session_state.recommendations

        st.subheader("🌍 Recommended Destinations")

        st.caption(
            f"Based on your search: {st.session_state.last_query}"
        )

        for idx, row in recommendations.iterrows():

            destination = str(row["destinationname"])
            state = str(row["state"])

            with st.container(border=True):

                st.markdown(
                    f"### 📍 {destination}, {state}"
                )

                # Destination information
                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Travel Category",
                    str(row["type"])
                )

                col2.metric(
                    "Budget Level",
                    str(row["budget"])
                )

                col3.metric(
                    "Dataset Rating",
                    f"⭐ {float(row['rating']):.1f}"
                )

                # Recommendation score
                if "match_score" in row.index:

                    st.progress(
                        max(
                            0.0,
                            min(float(row["match_score"]) / 100, 1.0)
                        )
                    )

                    st.caption(
                        f"Recommendation match score: "
                        f"{float(row['match_score']):.2f}/100"
                    )

                # Recommendation explanation
                if "recommendation_reason" in row.index:

                    st.markdown("**Why this destination matches:**")

                    st.write(row["recommendation_reason"])

                # Weather information
                with st.spinner(f"Checking weather in {destination}..."):

                    weather_info = get_weather(destination)

                st.write(
                    f"🌤️ **Current Weather:** {weather_info}"
                )

                # Itinerary generation
                itinerary_key = f"{destination}_{state}"

                if st.button(
                    f"🧳 Generate {days}-Day Itinerary",
                    key=f"itinerary_{idx}",
                    use_container_width=True
                ):

                    try:
                        with st.spinner(
                            "Generating your personalized itinerary..."
                        ):

                            plan = generate_itinerary(
                                destination,
                                state,
                                str(row["type"]),
                                str(row["budget"]),
                                days
                            )

                            st.session_state.itinerary_results[
                                itinerary_key
                            ] = plan

                    except Exception as error:

                        st.error(
                            "Unable to generate the itinerary. "
                            "Please check your Gemini API configuration."
                        )

                        st.exception(error)

                # Display previously generated itinerary
                if itinerary_key in st.session_state.itinerary_results:

                    st.markdown("---")
                    st.markdown("#### 🗓️ Your Travel Itinerary")

                    st.markdown(
                        st.session_state.itinerary_results[itinerary_key]
                    )


    else:

        st.info(
            "Enter your travel preferences on the left "
            "to discover suitable destinations."
        )


# --------------------------------------------------
# 8. DATASET ANALYTICS
# --------------------------------------------------

st.markdown("---")

st.subheader("📊 Destination Dataset Analytics")

@st.cache_data
def load_chart_data():

    data = pd.read_csv("holiday_destination_india_dataset.csv")

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "", regex=False)
    )

    return data


try:

    df_analytics = load_chart_data()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Destinations",
        f"{len(df_analytics):,}"
    )

    if "state" in df_analytics.columns:

        col2.metric(
            "States Represented",
            df_analytics["state"].nunique()
        )

    if "type" in df_analytics.columns:

        col3.metric(
            "Travel Categories",
            df_analytics["type"].nunique()
        )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        if "state" in df_analytics.columns:

            st.markdown("**Destination Distribution by State**")

            state_counts = (
                df_analytics["state"]
                .value_counts()
                .head(10)
            )

            st.bar_chart(state_counts)

    with chart_col2:

        if "type" in df_analytics.columns:

            st.markdown("**Destination Distribution by Category**")

            type_counts = (
                df_analytics["type"]
                .value_counts()
            )

            st.bar_chart(type_counts)

except Exception as error:

    st.warning(
        "Dataset analytics could not be loaded. "
        "Please verify the dataset file and its columns."
    )

    st.exception(error)


# --------------------------------------------------
# 9. APPLICATION FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "AI Smart Travel Planner | Built with Python, "
    "Streamlit, Sentence Transformers, Gemini API and OpenWeather API"
)

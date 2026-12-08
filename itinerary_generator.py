
import os
import streamlit as st
import google.generativeai as genai


MODEL_NAME = "gemini-2.5-flash"


def get_gemini_api_key():
    """Retrieve Gemini API key securely."""

    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        return api_key

    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def generate_itinerary(
    destination,
    state,
    travel_type,
    budget,
    days
):
    """
    Generate a structured travel itinerary using Gemini.
    """

    if not destination or not state:
        return "Destination information is incomplete."

    if not isinstance(days, int) or not 1 <= days <= 10:
        return "Please select a trip duration between 1 and 10 days."

    api_key = get_gemini_api_key()

    if not api_key:
        return (
            "Gemini service is not configured. "
            "Please add GEMINI_API_KEY to your environment or Hugging Face secrets."
        )

    prompt = f"""
You are an experienced travel planning assistant specializing in Indian destinations.

Create a practical, well-organized {days}-day travel itinerary.

TRAVEL DETAILS:
- Destination: {destination}
- State: {state}
- Travel Category: {travel_type}
- Budget Level: {budget}
- Duration: {days} days

REQUIREMENTS:

1. Organize the itinerary day by day.
2. Suggest relevant attractions and activities.
3. Keep each day's schedule geographically practical.
4. Include a reasonable morning, afternoon and evening plan.
5. Mention local vegetarian food options where relevant.
6. Include cultural experiences or local highlights when appropriate.
7. Avoid repeating the same attractions.
8. Consider the selected budget level.
9. Do not invent exact ticket prices, opening hours or travel times.
10. If a detail is uncertain, clearly mention that the traveler should verify it.
11. Include practical travel tips at the end.

OUTPUT FORMAT:

# {destination} Travel Itinerary

## Day 1: [Theme]
- Morning:
- Afternoon:
- Evening:
- Local food suggestion:

Continue for all {days} days.

## Practical Travel Tips
- ...

Keep the itinerary informative, realistic and easy to follow.
"""

    try:

        genai.configure(api_key=api_key)

        model = genai.GenerativeModel(MODEL_NAME)

        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.7,
                "max_output_tokens": 2500
            }
        )

        if not response or not response.text:
            return "The AI could not generate an itinerary. Please try again."

        return response.text.strip()

    except Exception as error:

        return (
            "Unable to generate the itinerary at the moment. "
            "Please verify your Gemini API configuration and try again. "
            f"\n\nTechnical details: {str(error)}"
        )
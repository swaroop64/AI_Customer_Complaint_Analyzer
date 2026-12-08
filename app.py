
import os
import json
import re

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError


# Load environment variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=API_KEY) if API_KEY else None


def analyze_customer_complaint(customer_complaint):

    prompt = f"""
    You are an experienced customer support analyst.

    Analyze this customer complaint:
    {customer_complaint}

    Identify:
    1. Category: Payment, Technical Support, Account Issues
    2. Priority: Low, Medium, High
    3. Sentiment: Positive, Negative, Neutral
    4. Short summary
    5. Helpful customer response

    Return ONLY valid JSON with these keys:
    category, priority, sentiment, summary, response.

    Do not invent transaction details.
    Do not claim an issue has been resolved.
    """

    try:

        response = client.models.generate_content(
            model="gemma-4-31b-it",
            contents=prompt
        )

        if not response.text:
            return {"error": "Gemini returned an empty response."}

        response_text = response.text.strip()

        # Remove Markdown JSON fences if present
        response_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response_text,
            flags=re.IGNORECASE
        ).strip()

        result = json.loads(response_text)

        if not isinstance(result, dict):
            return {"error": "AI response must be a JSON object."}

        required_keys = {
            "category", "priority", "sentiment", "summary", "response"
        }

        if not required_keys.issubset(result.keys()):
            return {"error": "AI response is missing required fields."}

        if result["category"] not in [
            "Payment", "Technical Support", "Account Issues"
        ]:
            return {"error": "Invalid complaint category."}

        if result["priority"] not in ["Low", "Medium", "High"]:
            return {"error": "Invalid priority."}

        if result["sentiment"] not in [
            "Positive", "Negative", "Neutral"
        ]:
            return {"error": "Invalid sentiment."}

        for key in ["summary", "response"]:
            if not isinstance(result[key], str) or not result[key].strip():
                return {"error": f"Invalid field: {key}"}

        return result

    except APIError as error:
        print("Gemini API Error:", repr(error))
        return {"error": f"Gemini API Error: {error}"}

    except json.JSONDecodeError:
        return {"error": "Gemini returned invalid JSON."}

    except Exception as error:
        print("Unexpected Error:", error)
        return {"error": "An unexpected error occurred."}


# -----------------------------------
# STREAMLIT USER INTERFACE
# -----------------------------------

st.set_page_config(
    page_title="AI Complaint Analyzer",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Customer Complaint Analyzer")

st.write(
    "Analyze customer complaints using "
    "Generative AI."
)

if not API_KEY:
    st.error("Gemini API key is missing. Check your .env file.")

elif client is None:
    st.error("Gemini client could not be initialized.")

else:

    complaint = st.text_area(
        "Enter customer complaint:",
        placeholder="Example: My payment was deducted but my order was not confirmed."
    )

    if st.button("Analyze Complaint"):

        if not complaint.strip():

            st.warning("Please enter a customer complaint.")

        else:

            with st.spinner("Analyzing complaint using Gemini..."):

                result = analyze_customer_complaint(complaint)

            if "error" in result:

                st.error(result["error"])

            else:

                st.success("Complaint analyzed successfully!")

                st.subheader("Analysis Results")

                st.write("**Category:**", result["category"])
                st.write("**Priority:**", result["priority"])
                st.write("**Sentiment:**", result["sentiment"])

                st.subheader("Complaint Summary")
                st.write(result["summary"])

                st.subheader("Suggested Customer Response")
                st.write(result["response"])

                with st.expander("View Raw JSON"):
                    st.json(result)

import streamlit as st
import pdfplumber
import os
from dotenv import load_dotenv
import openai
import tiktoken  # Ensure you have this library installed

# Load environment variables
load_dotenv()

# Get OpenAI API key from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    st.error("❌ OpenAI API key not found. Make sure you have a .env file with OPENAI_API_KEY set.")
    st.stop()

# Initialize OpenAI API client
openai.api_key = openai_api_key

# Function to estimate tokens
def estimate_tokens(text):
    # Use a known encoding for the model
    encoding = tiktoken.get_encoding("cl100k_base")  # Example encoding for GPT-3.5
    tokens = encoding.encode(text)
    return len(tokens)

# Function to estimate cost
def estimate_cost(tokens, cost_per_1000_tokens):
    return (tokens / 1000) * cost_per_1000_tokens

# Function to split text into sections
def split_text_into_sections(text, num_sections=10):
    section_length = len(text) // num_sections
    return [text[i:i + section_length] for i in range(0, len(text), section_length)]

# Function to summarize text using GPT-3.5
def summarize_text(text):
    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",  # Use the GPT-3.5 model
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Summarize the main points of the following text:\n\n{text}"}
            ],
            max_tokens=500,  # Adjust based on your needs
            temperature=0.5
        )
        return response.choices[0].message['content'].strip()
    except openai.error.OpenAIError as e:
        st.error(f"An error occurred during summarization: {e}")
    return None

# Function to perform SWOT analysis
def swot_analysis(summary):
    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",  # Use the GPT-3.5 model
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Perform a SWOT analysis on the following summary:\n\n{summary}"}
            ],
            max_tokens=500,  # Adjust based on your needs
            temperature=0.5
        )
        return response.choices[0].message['content'].strip()
    except openai.error.OpenAIError as e:
        st.error(f"An error occurred during SWOT analysis: {e}")
    return None

# Streamlit app
st.title("10-K PDF Summarizer and SWOT Analysis")

# File uploader
uploaded_file = st.file_uploader("Upload a 10-K PDF", type="pdf")

if uploaded_file is not None:
    try:
        # Open the PDF file
        with pdfplumber.open(uploaded_file) as pdf:
            # Extract text from each page
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
                else:
                    st.warning(f"Page {page.page_number} contains no readable text.")

        if not text.strip():
            st.error("The PDF contains no readable text.")
        else:
            # Estimate tokens and cost
            total_tokens = estimate_tokens(text)
            cost_per_1000_tokens = 0.02  # Example cost for GPT-3.5, replace with actual cost from OpenAI pricing
            estimated_cost = estimate_cost(total_tokens, cost_per_1000_tokens)

            st.write(f"Estimated tokens: {total_tokens}")
            st.write(f"Estimated cost: ${estimated_cost:.2f}")

            # Confirmation button
            if st.button("Proceed with Summarization and SWOT Analysis"):
                # Split text into sections
                sections = split_text_into_sections(text)

                # Summarize each section
                summaries = [summarize_text(section) for section in sections]

                # Combine summaries
                combined_summary = " ".join(summaries)
                st.subheader("Combined Document Summary")
                st.write(combined_summary)

                # Perform SWOT analysis
                swot = swot_analysis(combined_summary)
                st.subheader("SWOT Analysis")
                st.write(swot)

    except Exception as e:
        st.error(f"An error occurred while processing the PDF: {e}")

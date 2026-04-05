
import streamlit as st
import requests
import json

import os

# API endpoint
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")

# Page config
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖"
)

# Header
st.title("📄 RAG Financial Chatbot")
st.caption("Chat with your financial documents")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask a question about your documents"):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")

        try:
            # Call API
            response = requests.post(API_URL, json={"question": prompt})
            response.raise_for_status()  # Raise an exception for bad status codes
            answer = response.json().get("answer", "No answer found.")
            
            message_placeholder.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

        except requests.exceptions.RequestException as e:
            error_message = f"Error: Could not connect to the API. Please ensure the API is running. Details: {e}"
            message_placeholder.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})
        except json.JSONDecodeError:
            error_message = "Error: Invalid response from the API."
            message_placeholder.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})

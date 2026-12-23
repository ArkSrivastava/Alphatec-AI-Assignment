
from chatbot import Chatbot

import streamlit as st
import requests


# Page configuration
st.set_page_config(
    page_title="Alphatec AI Assistant",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)


WELCOME_MESSAGE = (
    "Hello! Welcome to Alphatec's AI Assistant.\n\n"
    "I can help you explore Alphatec's products, brands, "
    "services and audio-visual solutions.\n\n"
    "How can I assist you today?"
)


# Initialize chatbot once per session
if "chatbot" not in st.session_state:

    with st.spinner("Loading Alphatec AI Assistant..."):
        try:
            st.session_state.chatbot = Chatbot()

        except (ValueError, OSError) as error:
            st.error(f"Unable to initialize chatbot: {error}")
            st.stop()


# Initialize conversation history
if "messages" not in st.session_state:

    st.session_state.messages = [{
        "role": "assistant",
        "content": WELCOME_MESSAGE,
        "sources": []
    }]


chatbot = st.session_state.chatbot


# Display a chat message and its sources
def display_message(message):

    with st.chat_message(message["role"]):

        if message["role"] == "user":
            st.text(message["content"])

        else:
            st.markdown(
                message["content"].replace("\n", "  \n")
            )

        if message.get("sources"):

            with st.expander("Sources", expanded=True):

                for i, url in enumerate(
                    message["sources"], 1
                ):
                    st.markdown(f"{i}. [{url}]({url})")


# Sidebar
suggested_prompt = None

with st.sidebar:

    st.title("ALPHATEC")

    st.caption("AI-powered Audio Visual Assistant")

    st.divider()

    if st.button(
        "＋ New conversation",
        use_container_width=True
    ):

        chatbot.clear_history()

        st.session_state.messages = [{
            "role": "assistant",
            "content": WELCOME_MESSAGE,
            "sources": []
        }]

        st.rerun()

    st.subheader("Suggested questions")

    questions = [
        "Tell me about Alphatec.",
        "Which brands does Alphatec distribute?",
        "What solutions does Alphatec provide?",
        "How can I contact Alphatec?"
    ]

    # Disable unrelated suggestions during an enquiry
    enquiry_active = chatbot.agent.stage is not None

    for question in questions:

        if st.button(
            question,
            use_container_width=True,
            disabled=enquiry_active
        ):
            suggested_prompt = question

    st.divider()

    st.subheader("Customer enquiries")

    if enquiry_active:

        st.info("An enquiry is currently in progress.")

        if st.button(
            "Cancel enquiry",
            use_container_width=True
        ):
            suggested_prompt = "cancel"

    else:

        if st.button(
            "Register an enquiry",
            use_container_width=True,
            type="primary"
        ):
            suggested_prompt = "I want to register an enquiry."

    st.caption(
        "Use fictional details only. Messages are processed by Groq; "
        "confirmed enquiries are saved locally, not sent to Alphatec."
    )

    st.divider()

    st.subheader("Knowledge base")

    col1, col2 = st.columns(2)

    col1.metric(
        "Website pages",
        len(chatbot.pages)
    )

    col2.metric(
        "Text chunks",
        len(chatbot.retriever.chunks)
    )

    with st.expander("About the technology"):

        st.markdown("""
        - RAG architecture
        - MiniLM embeddings
        - FAISS vector database
        - TF-IDF hybrid search
        - Groq GPT-OSS-20B
        - Conversation memory
        - AI function calling
        - Local CSV storage
        """)

    st.divider()

    st.caption(
        "Developed by Ark Srivastava"
    )

    st.caption(
        "Alphatec AI Technical Assignment"
    )


# Main application
st.title("Alphatec AI Assistant")

st.caption(
    "Your intelligent guide to audio, video "
    "and integrated AV solutions."
)

st.divider()


# Display previous messages
for message in st.session_state.messages:
    display_message(message)


# Receive user input
user_input = st.chat_input(
    "Ask me anything about Alphatec..."
)

prompt = user_input or suggested_prompt


# Process user message
if prompt and prompt.strip():

    prompt = prompt.strip()

    user_message = {
        "role": "user",
        "content": prompt,
        "sources": []
    }

    st.session_state.messages.append(user_message)

    display_message(user_message)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer, sources = chatbot.answer(prompt)

            except requests.HTTPError as error:

                status = error.response.status_code

                sources = []

                if status == 429:

                    answer = (
                        "The AI service has reached its "
                        "temporary usage limit. "
                        "Please try again shortly."
                    )

                elif status == 401:

                    answer = (
                        "API authentication failed. "
                        "Please check your Groq API key."
                    )

                else:

                    answer = (
                        "The AI service could not complete "
                        "your request. Please try again."
                    )

            except requests.RequestException:

                answer = (
                    "Unable to connect to the AI service. "
                    "Please check your internet connection."
                )

                sources = []

            except OSError:

                answer = (
                    "Unable to access local storage. "
                    "Please check file permissions."
                )

                sources = []

            except (ValueError, KeyError, TypeError, IndexError):

                answer = (
                    "Unable to process the response. "
                    "Please try again."
                )

                sources = []

        st.markdown(answer.replace("\n", "  \n"))

        if sources:

            with st.expander("Sources", expanded=True):

                for i, url in enumerate(sources, 1):

                    st.markdown(f"{i}. [{url}]({url})")

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })

    # Refresh sidebar and conversation
    st.rerun()

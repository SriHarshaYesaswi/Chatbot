
import warnings
# Silence third-party deprecation noise
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated as an API.*")

import streamlit as st
import google.generativeai as genai
import speech_recognition as sr
import pygame
import os
import tempfile
from gtts import gTTS
from datetime import datetime

# --- 1. General Settings and API Configuration ---

# Set page configuration
st.set_page_config(
    page_title="Robo Coupler",
    page_icon="🤖",
    layout="wide"
)

# Apply custom CSS for the black sidebar and other style adjustments
st.markdown("""
<style>
    /* Set sidebar background to black */
    [data-testid="stSidebar"] {
        background-color: #000000;
    }
    /* Style the title in the sidebar */
    [data-testid="stSidebar"] .st-emotion-cache-183lzff {
        color: #FFFFFF;
    }
    /* Center the main title */
    .main-title {
        text-align: center;
        font-size: 2.5em;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- Google AI Studio API Key ---
# IMPORTANT: Replace "YOUR_API_KEY" with your actual key from Google AI Studio
# For deployment, it's recommended to use st.secrets for security
try:
    # Attempt to get the API key from Streamlit secrets
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except (FileNotFoundError, KeyError):
    # If secrets aren't found, fall back to a hardcoded key (for local development)
    # This is NOT recommended for production.
    st.warning("Google API Key not found in st.secrets. Please add it for this app to work.")
    GOOGLE_API_KEY = "YOUR_API_KEY" # Replace with your key for local testing

genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-pro')

# Initialize Pygame Mixer for audio playback
pygame.mixer.init()

# --- 2. Session State Management ---

# Initialize session state for chat history if it doesn't exist
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- 3. Helper Functions (Voice Input and Output) ---

def text_to_speech(text):
    """Converts text to speech and plays it."""
    try:
        tts = gTTS(text=text, lang='en')
        # Use a temporary file to save and play the audio
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            tts.save(fp.name)
            pygame.mixer.music.load(fp.name)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        os.remove(fp.name) # Clean up the temp file
    except Exception as e:
        st.error(f"Error in text-to-speech: {e}")

def get_voice_input():
    """Listens for voice input and returns the recognized text."""
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Listening...")
        r.adjust_for_ambient_noise(source) # Adjust for noise
        audio = r.listen(source)
    try:
        st.info("Recognizing...")
        text = r.recognize_google(audio)
        st.success(f"You said: {text}")
        return text
    except sr.UnknownValueError:
        st.warning("Could not understand the audio. Please try again.")
        return None
    except sr.RequestError as e:
        st.error(f"Could not request results from Google Speech Recognition service; {e}")
        return None

# --- 4. UI Rendering (Sidebar and Main Chat) ---

# --- Sidebar ---
with st.sidebar:
    # You can use st.image("path/to/your/logo.png") if you have a logo file
    st.title("🤖 Robo Coupler")
    
    if st.button("New Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun() # Rerun the app to clear the chat display

    st.subheader("Recent Chats")
    # This is a placeholder for chat history functionality.
    # A more advanced implementation would save/load chats.
    for i, chat in enumerate(st.session_state.chat_history[::2]): # Show user prompts
        if st.button(f"Chat {i+1}: {chat['parts'][0][:25]}...", key=f"history_{i}"):
            # Logic to load this chat would go here
            pass

# --- Main Chat Interface ---
st.markdown('<h1 class="main-title">Chatbot Name</h1>', unsafe_allow_html=True)
st.markdown("---")

# Display chat history
for message in st.session_state.chat_history:
    role = "user" if message['role'] == 'user' else "assistant"
    with st.chat_message(role):
        st.markdown(message['parts'][0])

# --- Chat Input and Voice Button ---
# We use st.columns to place the text input and mic button side-by-side.
# This is a custom implementation to have a mic button next to the input field.
col1, col2 = st.columns([0.9, 0.1])

with col1:
    user_prompt = st.text_input("Enter your prompt here...", key="prompt_input", label_visibility="collapsed")

with col2:
    if st.button("🎤", key="mic_button", help="Click to use voice input"):
        voice_prompt = get_voice_input()
        if voice_prompt:
            user_prompt = voice_prompt # Use voice input as the prompt
            st.session_state.prompt_input = user_prompt # Update text box

# --- 5. Backend Logic ---
# Process the prompt (either from text or voice)
if user_prompt:
    # Add user's message to chat history
    st.session_state.chat_history.append({"role": "user", "parts": [user_prompt]})
    
    # Display user's message
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Get model's response
    with st.spinner("Thinking..."):
        try:
            response = model.generate_content(st.session_state.chat_history)
            bot_response = response.text
            
            # Add model's response to chat history
            st.session_state.chat_history.append({"role": "model", "parts": [bot_response]})
            
            # Display model's response
            with st.chat_message("assistant"):
                st.markdown(bot_response)
            
            # Convert response to speech
            text_to_speech(bot_response)
            
            # Rerun to clear the input box after submission
            st.rerun()

        except Exception as e:
            st.error(f"An error occurred: {e}")
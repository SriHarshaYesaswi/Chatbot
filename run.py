import warnings
# Silence third-party deprecation noise that can appear during imports
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated as an API.*")

import streamlit as st
import google.generativeai as genai
import speech_recognition as sr
from gtts import gTTS
import pygame
import os
import tempfile
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import io

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Robo Coupler",
    page_icon="🤖", # This will be the icon in the browser tab
    layout="wide",
    initial_sidebar_state="expanded", # Sidebar is open by default
)

# --- 2. CUSTOM CSS FOR STYLING ---
# This CSS creates the black sidebar, styles the chat messages,
# and positions the chat input at the bottom.
st.markdown("""
<style>
    /* Main app background */
    .stApp {
        background-color: #23272b;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #000000;
        color: #FFFFFF;
    }

    /* Sidebar header (logo and name) */
    [data-testid="stSidebar"] [data-testid="stImage"] {
        margin-bottom: 10px; /* Space between logo and title */
    }
    [data-testid="stSidebar"] .st-emotion-cache-183lzff {
        padding-top: 0;
        font-size: 1.75rem; /* Larger font for the name */
        text-align: center; /* Center the title */
    }

    /* Sidebar buttons */
    [data-testid="stSidebar"] .stButton button {
        background-color: #333333;
        color: #FFFFFF;
        border-radius: 8px;
        border: 1px solid #444444;
        transition: background-color 0.3s, border-color 0.3s;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        background-color: #444444;
        border-color: #555555;
    }

    /* Main chat area title */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E1E1E;
        padding-top: 20px;
    }

    /* Chat input box at the bottom */
    .stChatInputContainer {
        border-top: 1px solid #E0E0E0;
        background-color: #23272b;
    }
    
    /* Style for the frequency display */
    .freq-container {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .freq-text {
        font-size: 48px;
        font-weight: bold;
        color: #262730;
    }

</style>
""", unsafe_allow_html=True)


# --- 3. API CONFIGURATION & INITIALIZATION ---
# The API key has been added directly to the code as requested.
# For better security during deployment, consider using Streamlit Secrets.
genai.configure(api_key='AIzaSyD6v4K0ufb7VHDpFX2B4QbKv8rrQFd6Emc')
model = genai.GenerativeModel('gemini-pro')

# Initialize Pygame Mixer for audio playback
pygame.mixer.init()

# --- 4. SESSION STATE MANAGEMENT ---
# This ensures that variables persist across user interactions.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [] # Stores the entire conversation
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = datetime.now().strftime("%Y%m%d%H%M%S") # Unique ID for each chat
if "all_chats" not in st.session_state:
    st.session_state.all_chats = {} # Dictionary to store all past chats


# --- 5. HELPER FUNCTIONS (VOICE & CHAT MANAGEMENT) ---

def text_to_speech(text):
    """Converts a given text string to speech and plays it back."""
    try:
        tts = gTTS(text=text, lang='en', tld='com')
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            tts.save(fp.name)
            pygame.mixer.music.load(fp.name)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        os.remove(fp.name) # Clean up the temporary file
    except Exception as e:
        st.error(f"Error during text-to-speech: {e}")

def get_voice_input_with_viz():
    """Listens for user input, displays frequency visualization, and returns the recognized text when user says 'exit'."""
    st.info("Listening... Speak now. Say 'exit' to finish.")
    
    # Placeholders for real-time updates
    fig_placeholder = st.empty()
    freq_placeholder = st.empty()
    
    r = sr.Recognizer()
    all_audio_data = []
    
    with sr.Microphone() as source:
        r.pause_threshold = 1
        r.adjust_for_ambient_noise(source, duration=1)
        
        while True:
            try:
                audio = r.listen(source, timeout=2, phrase_time_limit=5)
                audio_data = np.frombuffer(audio.get_raw_data(), dtype=np.int16)
                all_audio_data.extend(audio_data)

                # --- Frequency Calculation (Pitch) ---
                def calculate_pitch(samples, rate):
                    if len(samples) < 2: return 0
                    samples = samples - np.mean(samples)
                    corr = np.correlate(samples, samples, mode='full')
                    corr = corr[len(corr)//2:]
                    diff = np.diff(corr)
                    start_nodes = np.where(diff > 0)[0]
                    if len(start_nodes) == 0: return 0
                    peak = np.argmax(corr[start_nodes[0]:]) + start_nodes[0]
                    if peak == 0: return 0
                    return int(rate / peak)

                pitch = calculate_pitch(audio_data, source.SAMPLE_RATE)

                # --- Waveform Visualization ---
                fig, ax = plt.subplots(figsize=(8, 2))
                ax.plot(np.linspace(0, len(all_audio_data) / source.SAMPLE_RATE, num=len(all_audio_data)), all_audio_data, color='#007AFF')
                ax.set_title('Voice Waveform', color='white')
                ax.set_xlabel('Time (s)', color='white')
                ax.set_ylabel('Amplitude', color='white')
                ax.set_facecolor('#0E1117')
                fig.set_facecolor('#0E1117')
                ax.tick_params(axis='x', colors='white')
                ax.tick_params(axis='y', colors='white')
                buf = io.BytesIO()
                plt.tight_layout()
                plt.savefig(buf, format='png')
                plt.close(fig)
                fig_placeholder.image(buf.getvalue(), use_column_width=True)
                
                # --- Display Frequency ---
                freq_html = f'<div class="freq-container"><p class="freq-text">{pitch if pitch > 0 else "..."} Hz</p></div>'
                freq_placeholder.markdown(freq_html, unsafe_allow_html=True)

                # --- Speech Recognition and Exit Condition ---
                try:
                    text = r.recognize_google(audio).lower()
                    if 'exit' in text:
                        st.success("Recording finished.")
                        break
                except sr.UnknownValueError:
                    continue # Continue listening if speech is not understood
                except sr.RequestError as e:
                    st.error(f"Recognition service error; {e}")
                    break

            except sr.WaitTimeoutError:
                st.warning("No speech detected, listening again...")
                continue
            except Exception as e:
                st.error(f"An error occurred during listening: {e}")
                break

    # After loop, process the full audio
    if not all_audio_data:
        st.warning("No audio was recorded.")
        return None
        
    # Clear the visualization
    fig_placeholder.empty()
    freq_placeholder.empty()

    full_audio_data = np.array(all_audio_data, dtype=np.int16).tobytes()
    final_audio = sr.AudioData(full_audio_data, source.SAMPLE_RATE, 2)
    
    try:
        st.info("Recognizing full command...")
        final_text = r.recognize_google(final_audio)
        st.success("Command recognized!")
        return final_text
    except sr.UnknownValueError:
        st.warning("Could not understand the final command.")
        return None
    except sr.RequestError as e:
        st.error(f"Could not request results from recognition service; {e}")
        return None

def save_current_chat():
    """Saves the current chat history to the all_chats dictionary."""
    if st.session_state.chat_history:
        chat_id = st.session_state.current_chat_id
        st.session_state.all_chats[chat_id] = st.session_state.chat_history.copy()

def start_new_chat():
    """Saves the current chat and starts a new one."""
    save_current_chat()
    st.session_state.chat_history = []
    st.session_state.current_chat_id = datetime.now().strftime("%Y%m%d%H%M%S")

def load_chat(chat_id):
    """Loads a past chat session into the active view."""
    save_current_chat() # Save any ongoing chat before switching
    st.session_state.chat_history = st.session_state.all_chats.get(chat_id, [])
    st.session_state.current_chat_id = chat_id



# --- 6. UI - SIDEBAR ---
with st.sidebar:
    # --- Name ---
    st.title("Robo Coupler")

    # --- New Chat Button ---
    if st.button("➕ New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    # --- Recent Chats Section ---
    st.markdown("---")
    st.subheader("Recent History")

    # Display buttons for each saved chat session
    if not st.session_state.all_chats:
        st.caption("No past chats yet.")

    chat_ids = list(st.session_state.all_chats.keys())
    chat_ids.sort(reverse=True) # Show newest chats first

    for chat_id in chat_ids:
        # Use the first user prompt as the chat title
        chat_title = st.session_state.all_chats[chat_id][0]['parts'][0]
        if st.button(f"💬 {chat_title[:30]}...", key=chat_id, use_container_width=True):
            load_chat(chat_id)
            st.rerun()

    # --- User Login Details at the bottom ---
    if (
        not st.session_state.get("user_logged_in")
        and (not st.session_state.get("user_name") or not st.session_state.get("user_key") or not st.session_state.get("api_key"))
    ):
        st.markdown("---")
        st.subheader("User Login Details")
        user_name = st.text_input("Name:", value=st.secrets.get("username", ""), key="user_name")
        user_key = st.text_input("User Key:", value=st.secrets.get("secret_key", ""), key="user_key")
        api_key_input = st.text_input("API Key:", value=st.secrets.get("gemini_api_key", ""), key="api_key", type="password")
        if user_name and user_key and api_key_input:
            st.session_state.user_logged_in = True
    # After login, do not display user details at all


# --- 7. UI - MAIN CHAT INTERFACE ---
st.markdown('<h1 class="main-title">Robo Coupler AI</h1>', unsafe_allow_html=True)

# Display chat history
for message in st.session_state.chat_history:
    role = "assistant" if message['role'] == 'model' else message['role']
    with st.chat_message(role):
        st.markdown(message['parts'][0])

# --- 8. UI - CHAT INPUT & VOICE BUTTON ---
# We create a container at the bottom for the input elements.
input_container = st.container()

with input_container:
    # Use columns to place the text input and mic button side-by-side
    col1, col2 = st.columns([0.9, 0.1])
    with col1:
        # The prompt is captured by st.chat_input
        prompt = st.chat_input("What can I help you with today?")

    with col2:
        # This is a bit of a hack to make a standalone button next to chat_input
        st.markdown('<div style="height: 38px;"></div>', unsafe_allow_html=True) # Spacer
        if st.button("🎤", key="mic_button", help="Click to use voice input"):
            voice_prompt = get_voice_input_with_viz()
            if voice_prompt:
                prompt = voice_prompt # Use voice input as the prompt


# --- 9. BACKEND LOGIC ---
if prompt:
    # Add user's message to chat history and display it
    st.session_state.chat_history.append({"role": "user", "parts": [prompt]})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get and display model's response
    with st.spinner("Thinking..."):
        try:
            response = model.generate_content(st.session_state.chat_history)
            bot_response = response.text
            
            st.session_state.chat_history.append({"role": "model", "parts": [bot_response]})
            
            with st.chat_message("assistant"):
                st.markdown(bot_response)

            # Convert response to speech and save the current chat state
            text_to_speech(bot_response)
            save_current_chat()
            
            # Rerun to clear the input box
            st.rerun()

        except Exception as e:
            st.error(f"An error occurred while generating a response: {e}")


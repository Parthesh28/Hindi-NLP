# -*- coding: utf-8 -*-
"""
Final professional UI for Hindi News Classifier.
Simplified version: Shows only confidence scores.
"""
import os
import joblib
import gradio as gr
import numpy as np

# --- CONFIGURATION ---
MODEL_DIR = 'hindi_classifier_model'

# --- LOAD MODELS & ARTIFACTS ---
def load_models():
    """Load the trained model and preprocessing artifacts."""
    try:
        print(f"Loading models from '{MODEL_DIR}'...")
        model = joblib.load(os.path.join(MODEL_DIR, 'model.joblib'))
        tfidf = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib'))
        mlb = joblib.load(os.path.join(MODEL_DIR, 'multi_label_binarizer.joblib'))
        print("Models loaded successfully.")
        return model, tfidf, mlb
    except FileNotFoundError as e:
        print(f"Error: Could not find model files. {e}")
        print(f"Please ensure '{MODEL_DIR}' contains all required .joblib files.")
        exit()

model, tfidf_vectorizer, label_binarizer = load_models()

# --- CORE LOGIC (Simplified) ---
def get_confidence_scores(content):
    """
    Processes text to get model predictions and confidence scores.
    """
    # 1. Model Prediction
    input_tfidf = tfidf_vectorizer.transform([content])
    probabilities = model.predict_proba(input_tfidf)[0]
    
    # 2. Format Confidence Scores
    confidence_scores = {label_binarizer.classes_[i]: prob for i, prob in enumerate(probabilities)}
    
    return confidence_scores

def handle_submit(message):
    """
    Handles the Gradio form submission with loading state.
    """
    if not message.strip():
        # If input is empty, do nothing
        yield {
            message_input: "",
            welcome_screen: gr.update(visible=True),
            result_screen: gr.update(visible=False)
        }
        return

    # 1. First yield: Enter "Loading" state
    yield {
        welcome_screen: gr.update(visible=False),
        result_screen: gr.update(visible=False), # Hide old results
        message_input: gr.update(interactive=False),
        submit_btn: gr.update(value="Classifying...", interactive=False),
    }

    # 2. Process the input
    confidences = get_confidence_scores(message)

    # 3. Second yield: Show results and reset UI
    yield {
        result_screen: gr.update(visible=True),
        confidence_output: gr.update(value=confidences),
        message_input: gr.update(interactive=True, value=""),
        submit_btn: gr.update(value="Classify", interactive=True),
    }

# --- CSS STYLING ---
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root { --c-bg: #18181b; --c-border: #3f3f46; --c-text: #f4f4f5; --c-text-light: #a1a1aa; --c-accent: #ffffff; --c-accent-hover: #e4e4e7; --font-main: 'Inter', sans-serif; }
.gradio-container { background: var(--c-bg) !important; font-family: var(--font-main) !important; color: var(--c-text) !important; height: 100vh; overflow: hidden; }
.gradio-container footer { display: none !important; }
.block, .gr-box, .gradio-container > .flex, .gradio-container > .flex > .flex { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#app-container { height: 100vh; display: flex; flex-direction: column; }
#main-content { flex-grow: 1; display: flex; justify-content: center; align-items: center; padding: 2rem; overflow-y: auto; }
.content-wrapper { max-width: 720px; width: 100%; text-align: center; animation: fadeIn 0.5s ease-out forwards; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
#welcome-title { font-size: 3rem; font-weight: 700; letter-spacing: -0.025em; background: -webkit-linear-gradient(45deg, #e0e0e0, #a1a1aa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 1rem; }
#welcome-subtitle { font-size: 1.125rem; color: var(--c-text-light); line-height: 1.6; }
#result-header { font-size: 1.5rem; font-weight: 600; text-align: left; margin-bottom: 1rem; }
#input-section { padding: 1.5rem; background: var(--c-bg); border-top: 1px solid var(--c-border); flex-shrink: 0; }
#input-wrapper { max-width: 720px; margin: 0 auto; display: flex; flex-direction: column; gap: 1rem; }
#message-input textarea { width: 100% !important; background: var(--c-bg) !important; border: 1px solid var(--c-border) !important; border-radius: 0.5rem !important; padding: 0.9rem 1rem !important; font-size: 1rem !important; color: var(--c-text) !important; resize: none !important; line-height: 1.5 !important; transition: border-color 0.2s ease, box-shadow 0.2s ease !important; }
#message-input textarea:focus { outline: none !important; border-color: var(--c-accent) !important; box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.1) !important; }
#message-input textarea::placeholder { color: var(--c-text-light) !important; }
#classify-button { background: var(--c-accent) !important; color: var(--c-bg) !important; font-weight: 600 !important; border-radius: 0.5rem !important; border: none !important; padding: 0.9rem 1.5rem !important; cursor: pointer !important; transition: background-color 0.2s ease !important; align-self: center; min-width: 200px; }
#classify-button:hover { background: var(--c-accent-hover) !important; }
::-webkit-scrollbar { display: none; }
textarea { scrollbar-width: none; -ms-overflow-style: none; }
"""

# --- GRADIO INTERFACE DEFINITION ---
with gr.Blocks(css=custom_css, theme=gr.themes.Base(primary_hue="neutral", secondary_hue="neutral"), title="Hindi News Classifier") as iface:
    
    with gr.Column(elem_id="app-container"):
        with gr.Column(elem_id="main-content"):
            
            # Welcome Screen
            welcome_screen = gr.Column(elem_id="welcome-content", elem_classes=["content-wrapper"], visible=True)
            with welcome_screen:
                gr.HTML("""
                    <h1 id="welcome-title">Hindi News Classifier</h1>
                    <p id="welcome-subtitle">Enter a news article in Hindi below. The AI will analyze the text and determine its category.</p>
                """)

            # Result Screen (Simplified)
            result_screen = gr.Column(elem_id="result-content", elem_classes=["content-wrapper"], visible=False)
            with result_screen:
                gr.HTML('<h2 id="result-header">Classification Results</h2>')
                confidence_output = gr.Label(label="Confidence Scores", num_top_classes=5)
                
        # Bottom input bar
        with gr.Column(elem_id="input-section"):
            with gr.Column(elem_id="input-wrapper"):
                message_input = gr.Textbox(
                    elem_id="message-input",
                    placeholder="पेस्ट करें या अपनी समाचार सामग्री यहां टाइप करें...",
                    show_label=False,
                    lines=1,
                    max_lines=5,
                )
                submit_btn = gr.Button("Classify", elem_id="classify-button")
    
    # Define the interaction logic
    outputs_list = [
        welcome_screen,
        result_screen,
        message_input,
        submit_btn,
        confidence_output,
    ]

    submit_btn.click(
        fn=handle_submit,
        inputs=message_input,
        outputs=outputs_list,
        show_progress="hidden"
    )
    message_input.submit(
        fn=handle_submit,
        inputs=message_input,
        outputs=outputs_list,
        show_progress="hidden"
    )

if __name__ == "__main__":
    print("🚀 Launching Simplified Hindi News Classifier Interface...")
    iface.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
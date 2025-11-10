"""
AI Text Generator - Streamlit Frontend
A sentiment-aware text generation application with interactive UI.
"""

import streamlit as st
from sentiment_generator import SentimentTextGenerator
import time

# Page configuration
st.set_page_config(
    page_title="AI Sentiment Text Generator",
    page_icon="✍️",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 10px;
        border-radius: 5px;
    }
    .sentiment-negative {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 10px;
        border-radius: 5px;
    }
    .generated-text {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        line-height: 1.8;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_generator():
    """Load and cache the text generator model."""
    return SentimentTextGenerator()


def main():
    # Header
    st.markdown('<p class="main-header">✍️ AI Sentiment Text Generator</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Generate coherent paragraphs based on sentiment analysis</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Manual sentiment override
    use_manual_sentiment = st.sidebar.checkbox("Override Detected Sentiment")
    manual_sentiment = None
    
    if use_manual_sentiment:
        manual_sentiment = st.sidebar.selectbox(
            "Select Sentiment",
            ["POSITIVE", "NEGATIVE", "NEUTRAL"]
        )
    
    # Generation parameters
    st.sidebar.subheader("Generation Parameters")
    
    length = st.sidebar.slider(
        "Text Length (words)",
        min_value=50,
        max_value=500,
        value=200,
        step=50,
        help="Approximate length of generated text"
    )
    
    temperature = st.sidebar.slider(
        "Creativity",
        min_value=0.1,
        max_value=1.5,
        value=0.8,
        step=0.1,
        help="Higher values = more creative and varied text"
    )
    
    # Information section
    with st.sidebar.expander("ℹ️ How It Works"):
        st.write("""
        1. **Enter a prompt** describing what you want to write about
        2. The AI **analyzes sentiment** from your prompt
        3. Text is **generated** to match that sentiment
        4. You can **override** the detected sentiment manually
        
        **Tip**: Try prompts like:
        - "The benefits of renewable energy"
        - "Problems with social media"
        - "The future of space exploration"
        """)
    
    # Main content area
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("📝 Enter Your Prompt")
        prompt = st.text_area(
            "What would you like to generate text about?",
            height=120,
            placeholder="e.g., The impact of technology on society, Climate change solutions, etc.",
            help="Describe the topic you want the AI to write about"
        )
        
        generate_btn = st.button("🚀 Generate Text", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📊 Sentiment Analysis")
        sentiment_placeholder = st.empty()
        
        # Display example initially
        if not prompt:
            with sentiment_placeholder.container():
                st.info("Enter a prompt to see sentiment analysis")
    
    # Generation logic
    if generate_btn:
        if not prompt.strip():
            st.error("⚠️ Please enter a prompt first!")
            return
        
        # Load model with progress indicator
        with st.spinner("Loading AI models..."):
            try:
                generator = load_generator()
            except Exception as e:
                st.error(f"Error loading models: {str(e)}")
                return
        
        # Generate text with progress
        with st.spinner("Analyzing sentiment and generating text..."):
            try:
                start_time = time.time()
                
                # Generate text
                generated_text, sentiment_info = generator.generate_with_analysis(
                    prompt=prompt,
                    manual_sentiment=manual_sentiment,
                    length=length,
                    temperature=temperature
                )
                
                generation_time = time.time() - start_time
                
                # Display sentiment analysis
                with sentiment_placeholder.container():
                    detected = sentiment_info['detected_sentiment']
                    confidence = sentiment_info['confidence']
                    used = sentiment_info['used_sentiment']
                    
                    # Sentiment card
                    sentiment_class = "sentiment-positive" if detected == "POSITIVE" else "sentiment-negative"
                    
                    st.markdown(f"""
                    <div class="{sentiment_class}">
                        <strong>Detected Sentiment:</strong> {detected}<br>
                        <strong>Confidence:</strong> {confidence:.1%}<br>
                        <strong>Used Sentiment:</strong> {used}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if manual_sentiment and manual_sentiment != detected:
                        st.warning(f"⚠️ Overriding detected sentiment ({detected}) with manual selection ({manual_sentiment})")
                
                # Display generated text
                st.subheader("📄 Generated Text")
                st.markdown(f'<div class="generated-text">{generated_text}</div>', unsafe_allow_html=True)
                
                # Metadata
                word_count = len(generated_text.split())
                st.caption(f"Generated {word_count} words in {generation_time:.2f} seconds")
                
                # Download button
                st.download_button(
                    label="💾 Download Text",
                    data=generated_text,
                    file_name="generated_text.txt",
                    mime="text/plain"
                )
                
            except Exception as e:
                st.error(f"Error during generation: {str(e)}")
                st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with Streamlit, Transformers, and GPT-2 | Sentiment Analysis powered by DistilBERT</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
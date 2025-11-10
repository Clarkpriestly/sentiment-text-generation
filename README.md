# AI Sentiment Text Generator

A sophisticated AI application that generates coherent paragraphs and essays based on sentiment analysis of input prompts. The system automatically detects sentiment (positive, negative, neutral) and produces text aligned with that sentiment.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-red.svg)
![Transformers](https://img.shields.io/badge/Transformers-4.35.0-yellow.svg)

## 🌟 Features

- **Automatic Sentiment Detection**: Uses DistilBERT to analyze input prompt sentiment
- **Sentiment-Aware Text Generation**: GPT-2 model generates text matching the detected sentiment
- **Interactive Web Interface**: Clean, intuitive Streamlit-based UI
- **Manual Sentiment Override**: Users can manually select desired sentiment
- **Adjustable Parameters**: Control text length and creativity
- **Real-time Processing**: Instant feedback and generation
- **Download Capability**: Export generated text as .txt files

## 🏗️ Architecture

### Components

1. **Sentiment Analysis Module**
   - Model: `distilbert-base-uncased-finetuned-sst-2-english`
   - Purpose: Classify input text as POSITIVE or NEGATIVE
   - Provides confidence scores

2. **Text Generation Module**
   - Model: `gpt2`
   - Purpose: Generate coherent, sentiment-aligned text
   - Implements prompt engineering for sentiment conditioning

3. **Frontend Interface**
   - Framework: Streamlit
   - Features: Real-time interaction, parameter controls, visualization

### Technical Approach

The system uses a **two-stage pipeline**:

1. **Sentiment Analysis Stage**
   ```
   User Prompt → DistilBERT → Sentiment Classification (POSITIVE/NEGATIVE) + Confidence Score
   ```

2. **Text Generation Stage**
   ```
   Sentiment + User Prompt → Enhanced Prompt → GPT-2 → Generated Text
   ```

**Prompt Engineering Strategy**: We prepend sentiment-guiding phrases to the user's prompt:
- Positive: "Write an optimistic and uplifting paragraph about..."
- Negative: "Write a critical and pessimistic paragraph about..."
- Neutral: "Write an objective and balanced paragraph about..."

This conditions the generation model to produce sentiment-appropriate content.

## 🚀 Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (for model loading)
- Internet connection (first run only, to download models)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Clarkpriestly/sentiment-text-generator.git
cd sentiment-text-generator
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: First installation may take several minutes as it downloads pre-trained models (~1.5GB).

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your default browser at `http://localhost:8501`

## 📖 Usage Guide

### Basic Usage

1. **Enter a Prompt**: Type your topic in the text area
   - Example: "The benefits of renewable energy"

2. **Configure Settings** (Optional):
   - Adjust text length (50-500 words)
   - Modify creativity slider (0.1-1.5)
   - Override detected sentiment if desired

3. **Generate**: Click the "Generate Text" button

4. **Review Results**:
   - View detected sentiment and confidence
   - Read generated text
   - Download if satisfied

### Example Prompts

| Prompt | Expected Sentiment | Sample Use Case |
|--------|-------------------|-----------------|
| "The amazing advances in medical technology" | Positive | Blog post introduction |
| "The dangers of climate change" | Negative | Awareness article |
| "An overview of economic theories" | Neutral | Educational content |

### Advanced Features

#### Manual Sentiment Override

Enable "Override Detected Sentiment" in the sidebar to force generation in a specific sentiment regardless of prompt sentiment.

**Use case**: Generate positive text about a typically negative topic (e.g., positive angle on "traffic congestion solutions").

#### Parameter Tuning

- **Text Length**: Higher values generate longer paragraphs
- **Creativity (Temperature)**: 
  - 0.1-0.5: More focused, deterministic
  - 0.6-0.9: Balanced (recommended)
  - 1.0-1.5: Very creative, more random

## 📁 Project Structure

```
sentiment-text-generator/
│
├── app.py                      # Streamlit frontend application
├── sentiment_generator.py      # Core sentiment analysis and generation logic
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── .gitignore                  # Git ignore file
└── docs/                       # Additional documentation (optional)
    ├── methodology.md          # Detailed methodology
    └── challenges.md           # Development challenges and solutions
```
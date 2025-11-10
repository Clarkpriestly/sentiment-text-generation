"""
Sentiment-based Text Generator Module
This module handles sentiment analysis and text generation based on detected sentiment.
"""

import torch
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForCausalLM,
    set_seed
)
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class SentimentTextGenerator:
    """
    A class that combines sentiment analysis with text generation.
    Uses pre-trained models to detect sentiment and generate coherent text.
    """
    
    def __init__(self):
        """Initialize sentiment analyzer and text generator models."""
        print("Loading models... This may take a moment.")
        
        # Initialize sentiment analysis pipeline
        # Using distilbert-base-uncased-finetuned-sst-2-english for sentiment
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        
        # Initialize text generation model (GPT-2)
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.generator = AutoModelForCausalLM.from_pretrained("gpt2")
        
        # Set padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("Models loaded successfully!")
    
    def analyze_sentiment(self, text: str) -> Dict[str, any]:
        """
        Analyze the sentiment of input text.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict: Contains 'label' (POSITIVE/NEGATIVE) and 'score' (confidence)
        """
        result = self.sentiment_analyzer(text)[0]
        return result
    
    def create_sentiment_prompt(self, user_prompt: str, sentiment: str) -> str:
        """
        Create a prompt that guides the model to generate sentiment-aligned text.
        
        Args:
            user_prompt (str): Original user input
            sentiment (str): Detected sentiment (POSITIVE/NEGATIVE)
            
        Returns:
            str: Enhanced prompt for text generation
        """
        # Sentiment-specific prompt engineering
        sentiment_guides = {
            "POSITIVE": "Write an optimistic and uplifting paragraph about",
            "NEGATIVE": "Write a critical and pessimistic paragraph about",
            "NEUTRAL": "Write an objective and balanced paragraph about"
        }
        
        guide = sentiment_guides.get(sentiment, "Write a paragraph about")
        enhanced_prompt = f"{guide} {user_prompt}. "
        
        return enhanced_prompt
    
    def generate_text(
        self,
        prompt: str,
        sentiment: str = None,
        max_length: int = 200,
        temperature: float = 0.8,
        top_p: float = 0.9,
        seed: int = 42
    ) -> str:
        """
        Generate text based on prompt and sentiment.
        
        Args:
            prompt (str): Input prompt
            sentiment (str): Target sentiment (optional, will be detected if None)
            max_length (int): Maximum length of generated text
            temperature (float): Sampling temperature (higher = more random)
            top_p (float): Nucleus sampling parameter
            seed (int): Random seed for reproducibility
            
        Returns:
            str: Generated text
        """
        # Set seed for reproducibility
        set_seed(seed)
        
        # Detect sentiment if not provided
        if sentiment is None:
            sentiment_result = self.analyze_sentiment(prompt)
            sentiment = sentiment_result['label']
        
        # Create sentiment-conditioned prompt
        enhanced_prompt = self.create_sentiment_prompt(prompt, sentiment)
        
        # Encode the prompt
        inputs = self.tokenizer.encode(
            enhanced_prompt,
            return_tensors="pt",
            max_length=500,
            truncation=True
        )
        
        # Generate text
        with torch.no_grad():
            outputs = self.generator.generate(
                inputs,
                max_new_tokens=max_length,  # Use max_new_tokens instead of max_length
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id,
                no_repeat_ngram_size=3,  # Avoid repetition
                early_stopping=True
            )
        
        # Decode generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the prompt prefix from generated text
        # This gives us only the newly generated content
        if generated_text.startswith(enhanced_prompt):
            generated_text = generated_text[len(enhanced_prompt):].strip()
        
        return generated_text
    
    def generate_with_analysis(
        self,
        prompt: str,
        manual_sentiment: str = None,
        length: int = 200,
        temperature: float = 0.8
    ) -> Tuple[str, Dict[str, any]]:
        """
        Generate text and return both the text and sentiment analysis.
        
        Args:
            prompt (str): Input prompt
            manual_sentiment (str): Manually selected sentiment (overrides detection)
            length (int): Desired length of output
            temperature (float): Creativity parameter
            
        Returns:
            Tuple: (generated_text, sentiment_info)
        """
        # Analyze sentiment
        sentiment_analysis = self.analyze_sentiment(prompt)
        
        # Use manual sentiment if provided, otherwise use detected
        target_sentiment = manual_sentiment if manual_sentiment else sentiment_analysis['label']
        
        # Generate text
        generated_text = self.generate_text(
            prompt=prompt,
            sentiment=target_sentiment,
            max_length=length,
            temperature=temperature
        )
        
        # Prepare sentiment info
        sentiment_info = {
            'detected_sentiment': sentiment_analysis['label'],
            'confidence': sentiment_analysis['score'],
            'used_sentiment': target_sentiment
        }
        
        return generated_text, sentiment_info


# Helper function for testing
if __name__ == "__main__":
    # Test the generator
    generator = SentimentTextGenerator()
    
    test_prompt = "artificial intelligence in healthcare"
    text, info = generator.generate_with_analysis(test_prompt)
    
    print(f"Prompt: {test_prompt}")
    print(f"Detected Sentiment: {info['detected_sentiment']} ({info['confidence']:.2%})")
    print(f"Generated Text:\n{text}")
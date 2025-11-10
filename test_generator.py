"""
Test script for Sentiment Text Generator
Tests various aspects of the generation pipeline.
"""

from sentiment_generator import SentimentTextGenerator
import time


def test_sentiment_detection():
    """Test sentiment analysis on various inputs."""
    print("\n=== Testing Sentiment Detection ===")
    
    generator = SentimentTextGenerator()
    test_cases = [
        "I absolutely love this amazing technology",  # Positive
        "This is terrible and disappointing",        # Negative
        "The weather is sunny today"                 # Neutral/Mixed
    ]
    
    for text in test_cases:
        result = generator.analyze_sentiment(text)
        print(f"\nInput: {text}")
        print(f"Sentiment: {result['label']} (Confidence: {result['score']:.2%})")
    
    print("\n✅ Sentiment detection test completed")


def test_text_generation():
    """Test text generation with different sentiments and parameters."""
    print("\n=== Testing Text Generation ===")
    
    generator = SentimentTextGenerator()
    test_cases = [
        # (prompt, sentiment, temperature, length)
        ("artificial intelligence", None, 0.8, 100),        # Auto sentiment, normal temp
        ("climate change", "POSITIVE", 0.5, 150),          # Forced positive, low temp
        ("social media impact", "NEGATIVE", 1.0, 100)      # Forced negative, high temp
    ]
    
    for prompt, sentiment, temp, length in test_cases:
        print(f"\nPrompt: {prompt}")
        print(f"Settings: sentiment={sentiment}, temp={temp}, length={length}")
        
        start_time = time.time()
        text, info = generator.generate_with_analysis(
            prompt=prompt,
            manual_sentiment=sentiment,
            temperature=temp,
            length=length
        )
        
        print(f"Detected: {info['detected_sentiment']} ({info['confidence']:.2%})")
        print(f"Generated ({time.time() - start_time:.1f}s):\n{text[:150]}...")
    
    print("\n✅ Text generation test completed")


def test_edge_cases():
    """Test boundary conditions and error handling."""
    print("\n=== Testing Edge Cases ===")
    
    generator = SentimentTextGenerator()
    test_cases = [
        ("AI", 50),                                    # Very short prompt
        (" ".join(["technology"] * 20), 100),          # Long prompt
        ("good things and bad things", 75)             # Ambiguous sentiment
    ]
    
    for prompt, length in test_cases:
        print(f"\nTesting: {prompt[:50]}...")
        try:
            text, info = generator.generate_with_analysis(prompt, length=length)
            print(f"Success - Sentiment: {info['detected_sentiment']}")
        except Exception as e:
            print(f"Error: {str(e)}")
    
    print("\n✅ Edge cases test completed")


def run_all_tests():
    """Run all tests in sequence."""
    print("\nSENTIMENT TEXT GENERATOR - TEST SUITE")
    print("=" * 50)
    
    try:
        test_sentiment_detection()
        test_text_generation()
        test_edge_cases()
        print("\n✅ ALL TESTS COMPLETED SUCCESSFULLY!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
from collections import defaultdict, Counter
import random
import re


def simple_tokenizer(text, frequency_threshold=5):
    """Simple tokenizer that splits text into words."""
    # Convert to lowercase and extract words using regex
    tokens = re.findall(r"\b\w+\b", text.lower())

    if not frequency_threshold:
        return tokens

    # Count word frequencies
    word_counts = Counter(tokens)

    # Keep only words that meet the frequency threshold
    filtered_tokens = [
        token
        for token in tokens
        if word_counts[token] >= frequency_threshold
    ]

    return filtered_tokens


def analyze_bigrams(text, frequency_threshold=None):
    """Analyze text to compute bigram probabilities."""
    words = simple_tokenizer(text, frequency_threshold)

    # Create bigrams
    bigrams = list(zip(words[:-1], words[1:]))

    # Count bigram and unigram frequencies
    bigram_counts = Counter(bigrams)
    unigram_counts = Counter(words)

    # Compute bigram probabilities
    bigram_probs = defaultdict(dict)

    for (word1, word2), count in bigram_counts.items():
        bigram_probs[word1][word2] = (
            count / unigram_counts[word1]
        )

    return list(unigram_counts.keys()), bigram_probs


def generate_text(bigram_probs, start_word, num_words=20):
    """Generate text based on bigram probabilities."""
    current_word = start_word.lower()
    generated_words = [current_word]

    for _ in range(num_words - 1):
        next_words = bigram_probs.get(current_word)

        # If no continuation exists, stop generating
        if not next_words:
            break

        # Choose the next word based on probabilities
        next_word = random.choices(
            list(next_words.keys()),
            weights=next_words.values()
        )[0]

        generated_words.append(next_word)
        current_word = next_word

    return " ".join(generated_words)


class BigramModel:
    """
    Bigram language model used by the FastAPI application.

    The model is initialized with a corpus and stores the
    vocabulary and bigram probabilities for text generation.
    """

    def __init__(self, corpus):
        """
        Build the bigram model from the provided corpus.

        corpus can be either:
        - a single string, or
        - a list of strings
        """
        if isinstance(corpus, str):
            text = corpus
        else:
            text = " ".join(corpus)

        self.vocab, self.bigram_probs = analyze_bigrams(text)

    def generate_text(self, start_word, length=20):
        """
        Generate text beginning with start_word.

        length specifies the number of words to generate.
        """
        return generate_text(
            self.bigram_probs,
            start_word,
            num_words=length
        )

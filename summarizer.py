import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
import string
import os

# Ensure NLTK downloaded (you did this in setup)
# nltk.download('punkt')
# nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))

# Simple extractive summarizer (frequency based)
class ExtractiveSummarizer:
    def __init__(self):
        pass

    def build_frequency_table(self, text):
        freq_table = {}
        words = word_tokenize(text)
        for w in words:
            w_low = w.lower()
            if w_low in STOPWORDS or w_low in string.punctuation:
                continue
            freq_table[w_low] = freq_table.get(w_low, 0) + 1
        return freq_table

    def score_sentences(self, sentences, freq_table):
        sentence_value = {}
        for sent in sentences:
            words = word_tokenize(sent.lower())
            for w in words:
                if w in freq_table:
                    sentence_value[sent] = sentence_value.get(sent, 0) + freq_table[w]
        return sentence_value

    def summarize(self, text, factor=1.2):
        sentences = sent_tokenize(text)
        if not sentences:
            return ""
        freq_table = self.build_frequency_table(text)
        sentence_scores = self.score_sentences(sentences, freq_table)
        # average score
        avg = sum(sentence_scores.values()) / len(sentence_scores)
        summary = [s for s in sentences if sentence_scores.get(s,0) > factor * avg]
        return "\n".join(summary) if summary else " ".join(sentences[:2])

# Abstractive summarizer wrapper using Hugging Face pipelines
from transformers import pipeline

class AbstractiveSummarizer:
    def __init__(self, models=None):
        # models list with preference order
        self.models = models or ['google/pegasus-xsum','facebook/bart-large-cnn']
        self.pipelines = {}  # cache pipelines by model name

    def get_pipeline(self, model_name):
        if model_name in self.pipelines:
            return self.pipelines[model_name]
        pipe = pipeline("summarization", model=model_name, device=-1)  # device=-1 => CPU; change to 0 for GPU
        self.pipelines[model_name] = pipe
        return pipe

    def summarize(self, text, model_name=None, max_length=150, min_length=40):
        if not model_name:
            model_name = self.models[0]
        pipe = self.get_pipeline(model_name)
        # huggingface summarizers can accept long text; for very long texts chunking is better
        result = pipe(text, max_length=max_length, min_length=min_length, truncation=True)
        return result[0]['summary_text']

# Helper to extract text from file types
def extract_text_from_file(path):
    ext = path.rsplit('.',1)[1].lower()
    if ext in ['txt']:
        with open(path,'r',encoding='utf-8',errors='ignore') as f:
            return f.read()
    elif ext in ['pdf']:
        import pdfplumber
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    elif ext in ['docx']:
        import docx
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    else:
        return ""


import pytesseract
import cv2
import os
from summarizer import ExtractiveSummarizer, AbstractiveSummarizer

ext = ExtractiveSummarizer()
abs_model = AbstractiveSummarizer(models=['google/pegasus-xsum','facebook/bart-large-cnn'])

def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # basic thresholding
    _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

def image_to_insights(path):
    img_proc = preprocess_image(path)
    if img_proc is None:
        return {'error':'cannot read image'}
    # OCR
    text = pytesseract.image_to_string(img_proc)
    # naive approach: summarize OCR text
    extractive = ext.summarize(text)
    abstractive = abs_model.summarize(text, model_name='facebook/bart-large-cnn')
    # Basic template insights
    insights = {
        'ocr_text_snippet': text[:200],
        'extractive_summary': extractive,
        'abstractive_summary': abstractive,
        'narrative': generate_narrative(extractive, abstractive)
    }
    return insights

def generate_narrative(ext_summary, abs_summary):
    # small heuristic combining both
    narrative = "Executive Summary:\n"
    if ext_summary:
        narrative += ext_summary + "\n\n"
    narrative += "AI Rewrite:\n" + abs_summary
    return narrative


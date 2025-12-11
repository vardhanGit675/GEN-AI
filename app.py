import os
from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
from werkzeug.utils import secure_filename
from summarizer import ExtractiveSummarizer, AbstractiveSummarizer
from data_analyzer import analyze_dataframe, recommend_visuals
from ocr_insights import image_to_insights
import pandas as pd

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'txt','pdf','csv','xlsx','xls','docx','png','jpg','jpeg'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize summarizers (loads model on first use)
ext_summarizer = ExtractiveSummarizer()
abs_summarizer = AbstractiveSummarizer(models=['google/pegasus-xsum','facebook/bart-large-cnn'])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

# Text or file summarization endpoint
@app.route('/summarize', methods=['POST'])
def summarize():
    mode = request.form.get('mode','both') # 'extractive','abstractive','both'
    text = request.form.get('text','').strip()
    uploaded = None

    # If file uploaded, extract text
    if 'file' in request.files and request.files['file'].filename != '':
        f = request.files['file']
        if allowed_file(f.filename):
            filename = secure_filename(f.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(filepath)
            uploaded = filepath
            # If CSV/XLSX → analyze and produce text summary
            ext = filename.rsplit('.',1)[1].lower()
            if ext in ['csv','xlsx','xls']:
                df = pd.read_csv(filepath) if ext=='csv' else pd.read_excel(filepath)
                data_summary = analyze_dataframe(df)
                visuals = recommend_visuals(df)
                return jsonify({
                    'status':'ok',
                    'type':'dataset',
                    'data_summary': data_summary,
                    'visual_suggestions': visuals
                })
            else:
                # use helper to extract text from pdf/txt/docx
                from summarizer import extract_text_from_file
                text = extract_text_from_file(filepath)

    if not text:
        return jsonify({'status':'error','message':'No text provided'}), 400

    response = {}
    if mode in ['extractive','both']:
        response['extractive'] = ext_summarizer.summarize(text)
    if mode in ['abstractive','both']:
        # choose default model (pegasus)
        response['abstractive'] = abs_summarizer.summarize(text, model_name='google/pegasus-xsum')

    return jsonify({'status':'ok','result':response})

# Dashboard screenshot insight endpoint
@app.route('/analyze_dashboard', methods=['POST'])
def analyze_dashboard():
    if 'image' not in request.files:
        return jsonify({'status':'error','message':'No image provided'}), 400
    f = request.files['image']
    if f.filename == '':
        return jsonify({'status':'error','message':'No image provided'}), 400
    filename = secure_filename(f.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(filepath)
    insights = image_to_insights(filepath)
    return jsonify({'status':'ok','insights':insights})

if __name__ == '__main__':
    app.config['PROPAGATE_EXCEPTIONS'] = True
    app.run(debug=True, port=5000)

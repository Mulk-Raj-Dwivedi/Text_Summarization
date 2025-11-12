# Text_Summarization. Please find the python file on my drive - https://colab.research.google.com/drive/1QFZOpo4-bZZ5JQfkLBGQCchS99uxlyBd?usp=drive_link

🧠 Text Summarization using BART and Hugging Face Pipelines

This project demonstrates an automatic text summarization pipeline using the facebook/bart-large-cnn model from Hugging Face Transformers.
It processes long paragraphs and generates concise summaries while evaluating model performance using ROUGE and BERTScore metrics.

🚀 Features

Uses BART, a transformer-based encoder–decoder model pre-trained for abstractive summarization.

Evaluates summary quality using both lexical and semantic metrics.

Fully compatible with Google Colab and supports GPU acceleration (CUDA).

Stores model and dataset cache on Google Drive for reusability.

📂 Project Workflow

Environment Setup

Mount Google Drive for persistent storage

Configure Hugging Face cache directories

Authenticate Hugging Face Hub

Model Initialization

from transformers import pipeline
summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=0)


Summarization Example

summary = summarizer(text, max_length=50, min_length=10, do_sample=False)
print(summary[0]['summary_text'])


Evaluation Metrics

ROUGE: Measures overlap between generated and reference summaries

BERTScore: Measures semantic similarity using contextual embeddings

import evaluate
rouge = evaluate.load("rouge")
bertscore = evaluate.load("bertscore")
rouge_result = rouge.compute(predictions=preds, references=refs)
bert_result = bertscore.compute(predictions=preds, references=refs, lang="en")

📊 Results
Metric	Score	Interpretation
ROUGE-1	0.095	Low word overlap
ROUGE-2	0.053	Low phrase overlap
ROUGE-L	0.095	Moderate sequence match
BERTScore (F1)	0.85	High semantic similarity

🧩 Interpretation:
Although ROUGE values are low (due to paraphrased outputs), the BERTScore of 0.85 indicates strong semantic preservation — the summaries capture meaning effectively, even with different wording.

💡 Technologies Used

Python

PyTorch

Transformers (Hugging Face)

Evaluate and BERTScore libraries

Google Colab (GPU-enabled)

📈 Future Improvements

Fine-tune BART on domain-specific datasets.

Experiment with Pegasus or T5 models for comparison.

Implement human evaluation or context-aware metrics.

🏅 Example Output

Input:

Preventive medicine focuses on reducing disease burden through healthy lifestyle practices and early interventions.

Model Summary:

Preventive medicine emphasizes lifestyle changes and early detection to reduce chronic disease risks.

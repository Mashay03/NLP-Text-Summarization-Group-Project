# Cross-Lingual News Summarisation with Large Language Models

**KD04403 Natural Language Processing | Group Project | Semester 1, 2026/2027**  
Faculty of Computing and Informatics, Universiti Malaysia Sabah

## Project Overview

This project investigates cross-lingual abstractive news summarisation using two instruction-tuned large language models (LLMs): **Qwen3-4B-Instruct-2507** and **Gemma 3 4B IT**.

The models are evaluated on English and Indonesian BBC news articles from the XL-Sum dataset. Both LLMs use prompt-based summarisation, while a fine-tuned summarisation model (**mT5-XLSum**) and an extractive **Lead-1** baseline provide reference points for comparison.

The project evaluates summary quality using ROUGE-L and BERTScore, alongside computational performance measurements such as inference time, generation speed and GPU memory usage. A human evaluation and a Gradio-based demonstration application are also included.

## Team Members and Responsibilities

| Role | Member | Responsibility |
|---|---|---|
| P1 | Shamir | Dataset preparation, preprocessing, test sets, repository, Chapters 1–2 |
| P2 | Alan | Qwen3 and mT5-XLSum experiments, Chapter 3 (Qwen3 and mT5), Chapter 5 |
| P3 | Adib | Gemma 3 and Lead-1 experiments, Chapter 3 (Gemma), Chapter 4 |
| P4 | Asran | Evaluation, human assessment, demonstration application, Chapter 6 |

## Models

| Role | Model | Hugging Face ID | Size | Approach |
|---|---|---|---|---|
| LLM A | Qwen3-4B-Instruct-2507 | `Qwen/Qwen3-4B-Instruct-2507` | 4B | Zero-shot prompting |
| LLM B | Gemma 3 4B IT | `google/gemma-3-4b-it` | 4B | Zero-shot prompting |
| Fine-tuned baseline | mT5-XLSum | `csebuetnlp/mT5_multilingual_XLSum` | ~580M | Previously fine-tuned on XL-Sum |
| Extractive baseline | Lead-1 | Not applicable | Not applicable | First sentence extraction |

The two LLMs were selected because they are open-weight, instruction-tuned models with multilingual capabilities, including Indonesian support. Their similar parameter sizes provide a useful basis for comparison, although differences in architecture and execution environments remain relevant.

## Repository Structure

```text
NLP-Text-Summarization-Group-Project/
├── data/
│   ├── raw/
│   └── processed/
│       ├── en_test_200.csv
│       ├── id_test_200.csv
│       ├── dataset_stats.json
│       └── figures/
├── src/
│   ├── prepare_data.py
│   ├── prompts.py
│   ├── models.py
│   ├── run_model.py
│   ├── fewshot.py
│   ├── evaluate.py
│   ├── human_review.py
│   └── test_pipeline.py
├── app/
│   └── app.py
├── notebooks/
├── results/
├── requirements.txt
└── README.md
```

## Dataset

The project uses **XL-Sum v2.0** (Hasan et al., 2021), a multilingual abstractive summarisation dataset containing professionally written news articles and reference summaries across 44 languages.

Dataset source:  
https://huggingface.co/datasets/csebuetnlp/xlsum

The English and Indonesian subsets were selected for this project.

### Dataset preparation

The test datasets were prepared using the following process:

1. Download the official English and Indonesian XL-Sum datasets.
2. Load the official test splits.
3. Clean article text by removing URLs, normalising whitespace and removing empty or duplicate records.
4. Filter articles to retain those between 100 and 700 words.
5. Apply an input-length constraint of 512 mT5 tokens to maintain consistent article input across models.
6. Randomly select 200 articles per language using seed 42.

### Dataset statistics

| Dataset stage | English | Indonesian |
|---|---:|---:|
| Official test split | 11,535 | 4,780 |
| After word-length filtering | 9,604 | 4,183 |
| After token-length filtering | 5,115 | 2,672 |
| Final test sample | 200 | 200 |

The final evaluation dataset contains 400 articles: 200 English and 200 Indonesian.

The test sets are fixed to ensure that all models are evaluated using the same articles.

## Experimental Setup

The project uses Python, Hugging Face Transformers, PyTorch and Google Colab for model execution and experimentation.

The computational environment varied across experiments. Some model experiments were conducted using local hardware, while the Gradio demonstration was tested using a Google Colab Tesla T4 GPU. Therefore, inference-time measurements should be interpreted in the context of their respective execution environments.

### Hugging Face access

Gemma 3 is a gated model. Members running Gemma must:

1. Create a Hugging Face account.
2. Visit https://huggingface.co/google/gemma-3-4b-it.
3. Accept the model licence.
4. Generate a read-access token.
5. Configure the token securely in the execution environment.

Qwen3 and mT5-XLSum do not require gated model access.

### Installation

Clone the repository:

```bash
git clone https://github.com/Mashay03/NLP-Text-Summarization-Group-Project.git
cd NLP-Text-Summarization-Group-Project
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For Google Colab, select a GPU runtime when running experiments that require GPU acceleration.

## Running the Experiments

The following commands represent the project experiment workflow:

```bash
# Prepare the datasets
python src/prepare_data.py

# Prepare two-shot examples
python src/fewshot.py

# Run individual models
python src/run_model.py --model lead1
python src/run_model.py --model mt5
python src/run_model.py --model qwen
python src/run_model.py --model gemma

# Run two-shot experiments where supported
python src/run_model.py --model qwen --shots 2
python src/run_model.py --model gemma --shots 2

# Generate evaluation results
python src/evaluate.py

# Prepare the human evaluation sheet
python src/human_review.py make

# Launch the Gradio application
python app/app.py
```

An interrupted experiment can be resumed using the same command, subject to the script's existing output and checkpoint handling.

## Shared Experimental Conventions

The project follows these conventions to maintain consistency:

- All models use the same fixed English and Indonesian test datasets.
- The `sample_id` column is used to match articles and generated summaries across models.
- Both prompted LLMs use the shared prompt templates in `src/prompts.py`.
- Greedy decoding is used for the main zero-shot experiments.
- Generated summaries are stored with their corresponding sample identifiers.
- Model outputs and evaluation results are stored in the `results/` directory.

The main zero-shot prompts are:

**English**

```text
Summarise the following news article in one sentence of about 20 words.

Article: {text}

Summary:
```

**Indonesian**

```text
Ringkaskan artikel berita berikut dalam satu kalimat, sekitar 20 kata.

Artikel: {text}

Ringkasan:
```

## Evaluation Methodology

Evaluation was conducted using automatic metrics, human assessment, qualitative comparison and computational performance measurements.

### Automatic evaluation

The project uses:

- **ROUGE-L:** Measures longest common subsequence-based overlap between generated and reference summaries.
- **BERTScore F1:** Measures semantic similarity using contextual token representations.

### Automatic evaluation results

| Model | English ROUGE-L | English BERTScore F1 | Indonesian ROUGE-L | Indonesian BERTScore F1 |
|---|---:|---:|---:|---:|
| Lead-1 | 13.260 | 87.239 | 17.938 | 89.027 |
| mT5-XLSum | 30.730 | 91.473 | 33.262 | 92.006 |
| Qwen3 4B | 17.046 | 88.792 | 20.299 | 89.725 |
| Gemma 3 4B | 18.836 | 89.042 | 21.913 | 90.059 |

The results indicate that mT5-XLSum achieved the highest ROUGE-L and BERTScore F1 results in both languages. Among the prompted LLMs, Gemma 3 4B achieved slightly higher scores than Qwen3 4B. Both LLMs outperformed the Lead-1 baseline.

### Human evaluation

Human assessment was conducted using two reviewers who rated generated summaries on:

- Faithfulness, using a scale from 1 to 5.
- Fluency, using a scale from 1 to 5.

The combined results were:

| Evaluation dimension | Mean score |
|---|---:|
| Faithfulness | 3.99 / 5 |
| Fluency | 4.92 / 5 |

Exact inter-rater agreement was 49.3% for faithfulness and 89.3% for fluency.

Run `python src/final_review.py` from the repository root to reproduce the tables from [the final review](results/human_review_final.csv). Each article ID and exact summary must match one model output. The script rejects ambiguous or missing matches. Human scores cover 25 articles per language per model. Automatic scores cover 200 per language per model. Other review sheets are intermediate files.

### Qualitative comparison

Selected English and Indonesian examples were examined to compare reference summaries with the outputs from Lead-1, mT5-XLSum, Qwen3 4B and Gemma 3 4B.

The analysis focused on information preservation, omission of important details, factual consistency and readability.

### Computational performance

Inference time was measured to examine the computational cost of generating summaries. The results showed differences between models and languages.

Gemma 3 recorded the lowest average inference time in the displayed experiments. However, computational comparisons should be interpreted cautiously because the models were not all tested under identical hardware and software configurations.

## Gradio Demonstration

A Gradio-based application was developed to provide an interactive interface for the summarisation system.

The application includes:

- Article text input.
- English and Indonesian language selection.
- Lead-1, mT5-XLSum, Qwen3 4B and Gemma 3 4B model options.
- A two-shot prompting option for Qwen3 and Gemma 3.
- Generated summary display.
- Execution details where available.

### Demonstration testing status

| Model / Feature | Status |
|---|---|
| Lead-1 | Successfully tested |
| Qwen3 4B | Successfully generated an English summary |
| mT5-XLSum | Error encountered during testing |
| Gemma 3 4B | Error encountered during testing |
| Indonesian demonstration | Further validation required |
| Two-shot prompting | Not fully validated |

During the successful Qwen3 demonstration, the application recorded an inference time of 9.3 seconds, a generation speed of 2.1 tokens per second and peak GPU memory usage of 8.1 GB for the tested input.

The application is therefore presented as a prototype with partially validated model integration, rather than a fully validated deployment of all four models.

## Limitations

Several limitations affect the interpretation of the findings:

1. The evaluation covers only 200 articles per language and may not represent all news topics and writing styles.
2. The project focuses on English and Indonesian, so findings cannot automatically be generalised to other languages.
3. ROUGE-L and BERTScore do not independently establish factual correctness.
4. The report pools ratings across models. Model-level averages use a smaller sample than the automatic evaluation.
5. Computational measurements were collected under different execution environments, limiting direct hardware comparisons.
6. The Gradio application did not successfully validate all model options, and further testing is required for Gemma 3 and two-shot prompting.

## Known Issues

- Gemma 3 4B returned an error during Gradio demonstration testing.
- mT5-XLSum also encountered an error during the recorded Gradio test.
- Indonesian application testing and two-shot prompting require further validation.
- Hardware differences limit direct comparison of computational performance.

## AI Usage Declaration

Generative AI tools assisted with the development of parts of the project code and documentation, including the initial versions of data preparation scripts, model execution scripts, the experiments notebook, the Gradio application and this README.

The project team remains responsible for reviewing, testing and verifying the code, experimental outputs and written findings. Further details of AI usage are provided in Chapter 7 of the project report.

## References

Gemma Team. (2025). *Gemma 3 technical report*. arXiv:2503.19786. https://arxiv.org/abs/2503.19786

Hasan, T., Bhattacharjee, A., Islam, M. S., Mubasshir, K., Li, Y.-F., Kang, Y.-B., Rahman, M. S., & Shahriyar, R. (2021). XL-Sum: Large-scale multilingual abstractive summarization for 44 languages. In *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021* (pp. 4693–4703).

Qwen Team. (2025). *Qwen3 technical report*. arXiv:2505.09388. https://arxiv.org/abs/2505.09388

Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., & Raffel, C. (2021). mT5: A massively multilingual pre-trained text-to-text transformer. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (pp. 483–498).

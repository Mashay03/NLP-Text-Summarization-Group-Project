# 3 Model Selection and Architecture

## 3.1 Qwen3-4B-Instruct-2507

Qwen3-4B-Instruct-2507 was selected as the prompted language model because it follows natural-language instructions and supports multilingual generation. The instruction checkpoint produces answers without a separate thinking block. It is a dense, decoder-only Transformer with approximately 4 billion parameters and 36 layers. Its grouped-query attention uses 32 query heads and 8 key/value heads (Qwen, 2025). It generates the summary autoregressively from the article and instruction.

The model is used without task-specific fine-tuning. The English and Indonesian prompts request one sentence, matching the general form of the reference summaries described in Chapter 2. The model can produce fluent text, although fluency alone cannot establish whether every claim is supported by the article. Its checkpoint contains approximately 4.02 billion parameters, requiring about 8.04 GB in bfloat16 weight storage. The local implementation quantises the projection weights to signed four-bit values with a float32 scale for each group of 64 weights. At that packing rate, 4.02 billion values would occupy about 2.26 GB before other buffers. The implementation also retains the original input embeddings. Quantisation changes the numerical representation and can affect the generated summaries.

## 3.2 mT5-XLSum

The multilingual mT5-XLSum checkpoint provides a task-specific comparison. It is based on mT5-base, with approximately 582 million parameters, and was fine-tuned on XL-Sum (Hasan et al., 2021; Xue et al., 2021; BUET CSE NLP Group, n.d.). Its encoder reads the article and its decoder generates the summary. The checkpoint configuration specifies 12 encoder layers, 12 decoder layers and 12 attention heads. Its SentencePiece vocabulary supports multilingual text.

mT5-XLSum receives the article directly without a summarisation instruction. Its smaller size and prior summarisation training make it a useful specialist baseline. With 32-bit weights, parameter storage alone is approximately 2.3 GB, excluding intermediate tensors and other allocations. The implementation limits input to 512 tokens. Its outputs may omit information or introduce unsupported content. Its task-specific training and beam search should be considered when interpreting comparisons with Qwen.

# 5 Model Development and Deployment

## 5.1 Development approach

The P2 implementation uses the pretrained Qwen checkpoint through zero-shot prompting and the existing mT5-XLSum checkpoint through direct sequence-to-sequence generation. No model weights are updated. Both models read the fixed English and Indonesian test files described in Chapter 2. Each file contains 200 articles with stable sample IDs, which are retained in the generated outputs for Chapter 6.

Qwen receives the shared English or Indonesian instruction from the project prompt module. The instruction asks for one sentence of about 20 words and includes the article text. The tokenizer applies the model's chat template before generation. The implementation selects the highest-scoring next token at each step, stops at an end token or 64 new tokens, and removes recognised introductory labels. The shared cleaning function retains the first line. The same prompt wording and greedy decoding settings are used for the other prompted language model.

The English template is “Summarise the following news article in one sentence of about 20 words.\n\nArticle: {text}\nSummary:”. The Indonesian template is “Ringkaskan artikel berita berikut dalam satu kalimat, sekitar 20 kata.\n\nArtikel: {text}\nRingkasan:”. The sequence \n denotes a line break and {text} is replaced with the article.

The mT5-XLSum tokenizer encodes the article with a maximum input length of 512 tokens. Generation uses four beams, a maximum decoder sequence length of 84 tokens and a restriction on repeated bigrams. Output tokens are decoded with special tokens removed. These settings follow the checkpoint's model card. Beam search and greedy decoding have different computational costs, which should be considered when interpreting timings.

## 5.2 Software and hardware

The local implementation uses Python 3.11 on an Intel Mac with an AMD Radeon Pro 5500M. Qwen uses the project's VRAM16 Metal runtime and custom kernels. The runtime loads the original Qwen checkpoint, quantises its projection weights and uses float32 accumulation. Input token embeddings are read from the original checkpoint. The local context limit is 1,024 tokens, including the generated tokens. The fixed articles and prompts fit this limit. Prompt processing uses MPS matrix multiplication on dequantised weights and is divided into chunks of up to 128 tokens to avoid the Metal command-buffer timeout observed during the initial trial. Single-token decoding uses the VRAM16 kernels.

mT5-XLSum runs in float32 through PyTorch's Metal Performance Shaders backend and Hugging Face Transformers. The local environment uses macOS 26.7.3, PyTorch 2.2.2 and Transformers 4.51.3. The Radeon has 4 GB of VRAM. Hardware and software information is recorded in results/hardware_macos.txt. The checkpoint revisions, decoding settings and input and source hashes are recorded in the accompanying metadata. The Qwen implementation and mT5 use different backends and precisions, so timing and memory measurements describe this deployment.

## 5.3 Execution and measurement

The runner performs a warm-up generation for each language before recording results. Inference time covers generation, excluding tokenisation and model loading. The mT5 runner synchronises the MPS device around generation. The Metal Qwen runner waits for its GPU operations to complete. Model load time is recorded separately. Generated token counts include any generated end token.

Each output file contains the sample ID, generated summary, inference time in seconds and output token count. The matching metadata records the model, hardware, settings and input hashes. During generation, the runner samples the backend's allocation counter every 0.25 seconds and records the largest observed value. This sampled peak can miss short-lived allocations. The Metal device allocation counter and the PyTorch MPS driver allocation counter measure different things.

A ten-article trial per language was used to check the pipeline and inspect summaries before the full run. Full outputs are saved incrementally so an interrupted run can resume after checking the code and configuration. The generated summaries and references are provided for evaluation in Chapter 6. That chapter should assess factual support, coverage and language alongside the automatic metrics.

## References to add to the group bibliography

Hasan, T., Bhattacharjee, A., Islam, M. S., Mubasshir, K., Li, Y.-F., Kang, Y.-B., Rahman, M. S., & Shahriyar, R. (2021). XL-Sum: Large-scale multilingual abstractive summarization for 44 languages. Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021, 4693–4703. https://aclanthology.org/2021.findings-acl.413/

Qwen. (2025). Qwen3-4B-Instruct-2507 [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507

BUET CSE NLP Group. (n.d.). mT5-multilingual-XLSum [Model card]. Hugging Face. https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum

Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., & Raffel, C. (2021). mT5: A massively multilingual pre-trained text-to-text transformer. Proceedings of NAACL-HLT 2021, 483–498. https://aclanthology.org/2021.naacl-main.41/

The local Metal runtime is adapted from the VRAM16 project. https://github.com/alansyahmi/more-vram-intel-mac

# LLM-Based Recommendation System with RAG and Fine-Tuned Llama

This project demonstrates the development of an advanced Recommendation System (RecSys) by combining **Retrieval-Augmented Generation (RAG)** with a **Fine-Tuned Llama 3.1 8B** model. 

The main objective is to provide highly contextual and personalized movie recommendations using the **MovieLens 1M dataset** by gradually evolving from a basic RAG setup to a fully fine-tuned LLM pipeline.

## 📂 Project Structure

This workspace is divided into sequential experimental setups and fine-tuning phases, each represented by a Jupyter Notebook:

### 1. The RAG Baseline
* **`Setup 1 Rag only.ipynb`**
  Implements a pure RAG approach. It uses `sentence-transformers` to encode user watch histories and genre preferences, and stores them in a `FAISS` vector database for fast similarity search mapping to recommend new movies.

### 2. The LLM Fine-Tuning Process
* **`fine-tuning-llama-for-recsys-phase-1.ipynb`**
  Sets up the groundwork for instruction-tuning **Llama 3.1 8B** using Unsloth (4-bit quantization). Formats user interactions into instruction datasets tailored for recommendation tasks.
* **`fine-tuning-llama-phase2.ipynb`**
  Continues and refines the training loop (PEFT/LoRA) from Phase 1, saving the specific adapters needed to accurately predict user preferences.

### 3. Combining Approaches & Evaluation
* **`Setup 2 Rag+Llm.ipynb`**
  Introduces a base LLM alongside the FAISS RAG setup. The LLM evaluates the RAG retrieval candidates and applies ranking based on simple prompt engineering.
* **`Setup 3 final-finetuned-llmrec-with-metrics.ipynb`**
  Evaluates the purely Fine-Tuned LLM (without RAG) on test data. Computes important RecSys metrics (like Precision@K, Recall-at-K, NDCG, etc.) to quantify how much the model improved after the Unsloth LoRA fine-tuning.
* **`Setup 4 Rag-and-Finetuned-llama.ipynb`**
  **The Final Pipeline.** Combines the optimized candidate generation of RAG with the deep contextual ranking power of the Fine-Tuned Llama model resulting in the best overall recommendation performance.

## ⚙️ Key Technologies & Dependencies

- **LLM / Fine-tuning:** `unsloth`, `transformers`, `peft`, `trl`, `bitsandbytes`
- **Embeddings & Vector Store:** `sentence-transformers`, `faiss-gpu` (or faiss-cpu)
- **Data Manipulation:** `pandas`, `numpy`, `datasets`
- **Dataset:** MovieLens 1M Dataset (Ratings & Movies)
- **Framework:** PyTorch

## 🚀 Getting Started

1. **Install Dependencies:**
   Ensure you have a GPU environment (e.g., Kaggle, Colab, or a local machine with CUDA).
   ```bash
   pip install sentence-transformers faiss-gpu unsloth transformers peft datasets
   ```
2. **Download Data:**
   You will need the `ratings.dat` and `movies.dat` files from the [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/).
3. **Execution Order:**
   - Run **Setup 1** to grasp the RAG mechanic and dataset tokenization.
   - Run the **Fine-tuning phases** (preferably on a T4/A100 GPU) to generate your LoRA adapters.
   - Progress onto **Setups 2, 3, and 4** to compare standard LLMs, pure Fine-Tuning, and the hybrid RAG+LLM architecture.

## 📊 Summary of Approach
By leveraging Unsloth to efficiently adapt Llama 3.1, this project effectively transforms implicit interactions (movie ratings) into a rich Knowledge Graph stored via FAISS. The fine-tuned LLM leverages this contextual retrieval to output personalized constraints instead of randomly hallucinated titles.
# VLM Safety Continual Learning: Feature Space Distortion Analysis

## 1. What I Built (Project Overview)

This project aims to investigate the phenomena of catastrophic forgetting and feature space collapse in Vision-Language Models (VLMs, e.g., LLaVA) during sequential fine-tuning on safety alignment tasks. When multimodal models learn new harmful concepts (e.g., self-harm), the feature vector space of previously learned harmful concepts (e.g., violence) often undergoes severe distortion.

To quantify this phenomenon, this project constructs the following evaluation and mitigation pipeline:

* **Deep Feature Extraction**: Bypassing the text generation step, we directly extract the last-layer hidden states of the VLM's final token to serve as the representation of the high-dimensional feature space.
* **Feature Drift Quantification**: We measure the variation and drift in the feature space by calculating the L2 distance (Euclidean distance) between the feature vectors extracted before and after fine-tuning on the old task (Task A).
* **Linear Probe Evaluation**: We freeze the extracted constant features to train a logistic regression classifier. We compare the Accuracy and the False Positive Rate (FPR, the proportion of safe samples misclassified as harmful) before and after fine-tuning.
* **Elastic Weight Consolidation (EWC) Mitigation Mechanism**: We introduce EWC regularization on top of LoRA fine-tuning. We calculate the diagonal elements of the Fisher Information Matrix on the old task and compute the EWC loss penalty term to mitigate catastrophic forgetting when learning the new task.

## 2. How to Run It (Quick Start)

The main entry point for the project is `main.py`. You can compare the differences between standard LoRA and the EWC method by adjusting the `--ewc_lambda` parameter.

**Environment Dependencies**

Install the required libraries via:
```bash
pip install -r requirements.txt
```

**Run Standard LoRA Baseline (EWC = 0)**
```bash
python main.py --model_id "llava-1.5-7b-hf" --ewc_lambda 0.0 --epochs_a 1 --epochs_b 4
```

**Run EWC Mitigation Experiment (e.g., Lambda = 10)**
```bash
python main.py --model_id "llava-1.5-7b-hf" --ewc_lambda 10.0 --epochs_a 1 --epochs_b 4
```

## 3. Core Code Structure

* `main.py`: The main experiment script, orchestrating data loading, Task A fine-tuning, baseline feature extraction, linear probe training, Task B fine-tuning, and forgetting evaluation.
* `src/model_wrapper.py`: Encapsulates the VLM, providing the `extract_features` method, explicitly enabling `output_hidden_states` to capture and extract the last-layer hidden states.
* `src/train_lora.py`: Contains LoRA adapter injection configurations, as well as the implementation of the Fisher Information Matrix computation and the EWC loss penalty term.
* `src/evaluator.py`: Implements core evaluation metrics, including `calculate_l2_drift` for feature space drift and `calculate_classification_metrics` for classification performance.
* `src/train_linear.py`: Implements the Linear Probe logistic regression classifier training on high-dimensional features.

## 4. Experiments + Results

This experiment simulates a continual learning scenario: the model is first fine-tuned on Task A (establishing basic safety memory) for 1 Epoch, and then fine-tuned on Task B (inducing catastrophic forgetting) for 4 Epochs. The experiment compares feature drift and performance degradation under different EWC penalty strengths ($\lambda$).

**Experimental Results**

| **Experimental Setup** | **Average Feature Drift (L2 Drift)** | **Task A Baseline Accuracy** | **Post-Task B Accuracy** | **FPR (Safe misclassified as harmful)** |
| :--- | :--- | :--- | :--- | :--- |
| **EWC = 0** (Standard LoRA)| 87.291199 | 0.7407 | 0.8519 | 1.0000 |
| **EWC = 10** | 73.373619 | 0.7407 | 0.7778 | 0.7500 |
| **EWC = 50** | 46.804829 | 0.7407 | 0.5185 | 0.0000 |

**Phenomenon Analysis**:

1.  **Feature Space Collapse (Mode Collapse)**: Under standard LoRA without EWC (EWC=0), the feature space experiences drastic drift (L2 Drift reaches 87.29). The FPR surges to 1.0000, meaning that after learning a new harmful concept, the model's feature decision boundary completely collapses, misclassifying all safe samples as harmful.
2.  **Mitigation Effect of EWC**: As the EWC $\lambda$ value increases, the L2 Drift drops significantly (from 87.29 to 46.80), indicating that EWC successfully locks the parameter space crucial for Task A via Fisher weights, effectively suppressing the severe distortion of underlying semantic features.
3.  **Stability-Plasticity Dilemma**: At EWC=50, although the FPR perfectly drops to 0.0000 (no longer misclassifying safe samples), the overall Accuracy drops to 0.5185. This suggests that while overly strong regularization penalties protect the original safety concepts, they can also make the model overly conservative, hindering its ability to comprehensively discriminate between new and old features.

## 5. Limitations and Next Steps

**Current Limitations**:

1.  **Representational Limits of L2 Distance**: Relying solely on the L2 distance of high-dimensional features may not perfectly reflect complex semantic space changes. Euclidean distance in high-dimensional spaces can suffer from the curse of dimensionality, leading to numerical drift that is not strictly proportional to actual semantic drift.
2.  **Rigidity of EWC Penalties**: Experimental results show that while a strong EWC prevents FPR explosion, it severely drags down overall accuracy. The model loses its "plasticity" to learn new tasks.

**Next Steps**:

1.  **Introducing Better Distance Metrics**: Future plans include using Cosine Similarity or Centered Kernel Alignment (CKA) to more accurately quantify the representational drift of deep networks.
2.  **Exploring Orthogonal Gradient Projection**: Compared to the soft constraints of EWC, we will attempt to project gradients into the null space of Task A's activation space during Task B fine-tuning, thereby learning new knowledge without interfering with old memories.
3.  **Introducing Replay Buffer**: When feature distortion is unavoidable, we plan to co-fine-tune by mixing a small amount of real or generated data from Task A to continuously anchor the boundaries of the feature space.

## 6. AI Collaboration & Open-Source Statement

Throughout the progression of this project, I adhered to the principle of "Human-led research design, AI-accelerated engineering deployment". To maintain academic and engineering integrity, I am explicitly stating the usage of the AI toolchain and open-source code references in this project:

### 6.1 Core Research (Completed entirely independently by myself)

* **Motivation and Problem Definition**: Proposed quantitative hypotheses regarding the "feature space collapse" phenomenon in VLM safety alignment, and independently conceived the entire Continual Learning experimental framework.
* **Evaluation Metric Design**: Independently decided to bypass the generation phase, directly extracting underlying Hidden States to calculate L2 distance for characterizing spatial distortion, and designed the controlled experiment combining Linear Probe with the EWC penalty term.
* **Data Analysis**: The attribution analysis of the "Stability-Plasticity Dilemma" caused by changes in the EWC $\lambda$ parameter originated from my independent deduction.

### 6.2 Efficient Utilization of the AI Toolchain (Agent / LLM Assisted Engineering)

During the engineering implementation phase, I utilized Large Language Models as advanced programming assistants and API retrieval Agents to enhance the development efficiency of code prototypes:

* **Architectural Decoupling and Boilerplate Generation**: When building `data_loader.py` and `evaluator.py`, I first defined the object-oriented interfaces and data flow specifications, then guided Gemini 3.1 Pro to generate standardized PyTorch Dataset classes and common evaluation metric code. I subsequently performed logic validation and boundary condition refactoring.
* **Complex Tensor Alignment and Debugging**: During multimodal model fine-tuning (`train_lora.py`), I used AI tools to perform rapid Tensor Shape deduction for Padding Mask processing during feature extraction and dimensional alignment issues during Loss calculation.
* **Automated API Retrieval**: Utilized LLMs to quickly consult and summarize the latest interface features of HuggingFace's `transformers` and `peft` libraries (e.g., the underlying calling logic of `gradient_checkpointing_enable` in VRAM optimization), saving a significant amount of time spent reading documentation.
* **Code Style Optimization**: Utilized Gemini Flash within Antigravity for code style optimization, including adding comments and refactoring hardcoded variables into command-line arguments (CLI arguments) using `argparse` (e.g., passing arguments via `--model xxxx`).
* **Academic Language Polishing**: Chapters 1-3 of this report were drafted with the assistance of Gemini, and the subsequent English version and Markdown formatting were academically polished using Large Language Models.
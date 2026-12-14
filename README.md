# Aerospace 1C - Compliance Copilot
Break Through Tech AI Studio | Fall 2026

An AI-powered first-pass software compliance auditing system that evaluates software requirements against NASA NPR 7150.2D and provides supporting regulatory evidence for each verdict.

**[Live Application Demo](https://breakthroughtech-compliance-copilot.vercel.app/)**

## Tool-calling agent

Run `python scripts/run_agent_demo.py` to audit benchmark requirements through model-selected retrieval, checking, and gap-logging tools. See [the agent contract and run instructions](docs/agent-wrapper.md) and [the demonstration notebook](notebooks/Agent_Audit_Demo.ipynb). The agent reuses the validated baseline and exports compatible results plus tool traces.

## RAG audit baseline

Run the structured requirement audit with `python scripts/run_rag_demo.py` after installing `requirements.txt` in Python 3.10 or newer. See [setup, output schema, and validation](docs/rag-pipeline.md) and the [demonstration notebook](notebooks/RAG_Audit_Demo.ipynb). Measured results and remaining errors are in the [quality check](docs/rag-quality-check.md).


---

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Alan Guo         | @weihaog1     | Built the RAG audit pipeline and tool-calling compliance agent, implemented benchmark validation and citation verification, and developed and deployed the full-stack Compliance Copilot web application with interactive audits, source citations, audit history, and downloadable reports. |
| Nam Nguyen       | @bnam2103     |   Parsed NASA NPR 7150.2 into structured clause chunks. Implemented FAISS retrieval, caching, batching, API reliability improvements, and supported benchmark evaluation and validation.|
| Shahreen Chowdhury| @ShahreenC   |   Conducted benchmark evaluation research, developed a validation script to compare Baseline and Agent requirement IDs, and supported benchmark testing and troubleshooting.| 
| Meryum Sohail    | @MeryumSohail |  Co-developed the 50-requirement benchmark based on NASA NPR 7150.2D standards. Conducted research, supported model evaluation and comparison of the baseline RAG pipeline and tool-calling agent, and contributed to technical documentation and final presentation development.                                                                     |
| Garima Chauhan   | @garimac921   | Co-built the 50-requirement benchmark (28 Meets, 10 Partial, 12 Gap across 44 NPR 7150.2D clauses) and the precision/recall harness for clause retrieval and gap detection. Generated the JSON/Markdown gap reports: the final pipeline retrieved the correct clause for 50/50 requirements and matched expert verdicts on 37/50 (74%). Led error analysis of the 13 misses, which were all reasoning errors at the Partial boundary, including 5 false passes.                                                            |

---

## 🎯 **Project Highlights**

- Developed a compliance auditing system using Retrieval-Augmented Generation (RAG) and a tool-calling agent.
- Processed 130 NASA regulatory clauses and developed a benchmark of 50 synthetic software requirements.
- Achieved 100% clause retrieval accuracy, 96% citation accuracy, 74% verdict accuracy, and a gap detection F1-score of 0.81.
- Deployed a full-stack web application that provides compliance verdicts, regulatory citations, and downloadable audit reports.

---

## 👩🏽‍💻 **Setup and Installation**

[Launch Compliance Copilot](https://breakthroughtech-compliance-copilot.vercel.app/)

### **Local Setup**
| Directory | Purpose |
| --- | --- |
| `compliance_copilot/` | Core auditing and retrieval implementation |
| `data/` | Regulatory and benchmark datasets |
| `docs/` | Technical documentation |
| `notebooks/` | Demonstration notebooks |
| `outputs/` | Audit results and evaluation reports |
| `research/` | Project research |
| `scripts/` | Execution and evaluation scripts |
| `tests/` | Automated tests |

Requirements: Python 3.10 or newer, Git, and pip. A GPU is recommended for local model inference.

1. Clone the repository:

git clone https://github.com/Break-Through-Tech/Aerospace-1C-compliance-copilot.git

2. Navigate to the repository:

cd Aerospace-1C-compliance-copilot

3. Create a virtual environment:

python -m venv .venv-rag

4. Activate the environment:

macOS/Linux: source .venv-rag/bin/activate

Windows: .venv-rag\Scripts\activate.bat

5. Install dependencies:

pip install -r requirements.txt

6. Access the regulatory and benchmark datasets in the data directory. Required model weights are downloaded during initial local execution.

7. Run the RAG baseline:

python scripts/run_rag_demo.py

8. Run the tool-calling agent:

python scripts/run_agent_demo.py

## **Demonstration Notebooks**

Open the following notebooks in Jupyter and follow their setup instructions:

- RAG Audit Demo
- Agent Audit Demo

Alternatively, use the [live application](https://breakthroughtech-compliance-copilot.vercel.app/) to submit a requirement, review its verdict and citations, and download the audit report without local installation.

To perform a compliance audit:

* Enter a software requirement or select an existing example.
* Run the compliance audit.
* Review the compliance verdict and supporting reasoning.
* Examine the cited NASA regulatory clause.
* Download the audit report or revisit previous audits through the History page.

---

## 🏗️ **Project Overview**

Compliance Copilot was developed as part of the Break Through Tech AI Studio program to address software compliance auditing in aerospace engineering.

The project's objective is to automate first-pass compliance reviews against NASA NPR 7150.2D. The system retrieves relevant regulatory clauses and classifies software requirements as Meets, Partial, or Gap, providing supporting reasoning and citations.

Manual compliance reviews can be time-consuming and difficult to scale. Compliance Copilot aims to reduce repetitive review tasks, identify potential gaps earlier, and improve consistency and traceability. It is designed to support human reviewers rather than replace professional engineering judgment.

---

## 📊 **Data Exploration**

| Dataset | Source | Size | Format |
| --- | --- | --- | --- |
| Regulatory clause library | NASA NPR 7150.2D | 130 mandatory clauses | PDF converted into structured textual records |
| Synthetic benchmark | Team-developed | 50 requirements covering 44 regulatory clauses | Structured, labeled textual requirements |

The regulatory dataset contains clause identifiers, text, and source references. The benchmark contains requirement IDs, descriptions, expected clauses, and compliance verdicts.

### **Preprocessing**

The team extracted regulatory clauses, normalized 20 inconsistent identifiers, restored three incomplete clauses, and cleaned repeated terminology that affected retrieval. MiniLM was used to generate 384-dimensional embeddings, which were indexed using FAISS.

### **Exploratory Data Analysis**

**Figure 1: Benchmark Label Distribution**

<img width="781" height="335" alt="Screen Shot 2026-12-13 at 8 39 44 PM" src="https://github.com/user-attachments/assets/afaf3cf1-1137-4319-a136-fb8e3fefc0c4" />

The benchmark contains 28 Meets (56%), 10 Partial (20%), and 12 Gap (24%) requirements. The unequal distribution highlights the importance of evaluating individual compliance categories rather than relying solely on overall accuracy.

**Figure 2: Regulatory Clause Coverage**

<img width="727" height="402" alt="Screen Shot 2026-12-13 at 8 37 42 PM" src="https://github.com/user-attachments/assets/01c04997-c03e-4a21-950b-f1917c9f3e33" />

The benchmark covers 44 of 130 regulatory clauses (33.8%), limiting conclusions about performance across the entire regulatory library.

### **Challenges and Assumptions**

Complex PDF formatting, inconsistent identifiers, repeated terminology, and clauses containing multiple obligations created preprocessing and classification challenges. The benchmark is synthetic and relatively small, and its expected labels are assumed to provide an appropriate evaluation reference.

**Sources**: NASA NPR 7150.2D, Data Directory, RAG Quality Check, and Aerospace 1C Final Presentation.

---

## 🧠 **Model Development**

The project uses two approaches:

- **RAG Baseline**: Retrieves relevant regulatory clauses, evaluates the software requirement using a language model, and generates a validated compliance verdict with citations.
- **Tool-Calling Agent**: Dynamically selects retrieval, requirement-checking, and gap-logging tools to perform compliance audits.

### **Models and Tools**

| Technology | Purpose and Justification |
| --- | --- |
| MiniLM | Efficient semantic representation of regulatory text |
| FAISS | Fast similarity-based clause retrieval |
| Qwen3-4B | Local language model inference without an API key |
| Claude Haiku 5.5 | Hosted language model inference |
| Pydantic | Structured output validation |

RAG was selected to ground model responses in regulatory evidence, while the agent was developed to explore more flexible auditing workflows.

### **Feature Representation, Tuning and Evaluation**

Traditional feature selection and model training were not applicable because the project uses pretrained models. Instead, textual requirements were represented through semantic embeddings.

Optimization focused on text normalization, prompt refinement, model selection, and increasing retrieved candidates from five to ten.

The final evaluation used 50 synthetic requirements with known answers. Expected answers were excluded from model inputs. Because these examples informed development, the results represent development-benchmark performance rather than independent test performance.

### **Application Architecture**

The deployed application uses Next.js for the frontend, FastAPI for the backend, MiniLM with ONNX for retrieval, Claude for hosted inference, and PostgreSQL for storing audit results.

**Sources**: RAG Pipeline, Agent Documentation, and Aerospace 1C Final Presentation.

---

## 💻 Code Highlights
| File | Description |
| --- | --- |
| [run_rag_demo.py](scripts/run_rag_demo.py) | Executes the RAG auditing pipeline. |
| [run_agent_demo.py](scripts/run_agent_demo.py) | Executes the tool-calling agent and records tool traces. |
| [summarize_rag_run.py](scripts/summarize_rag_run.py) | Calculates benchmark evaluation metrics. |
| [compare_retrieval.py](scripts/compare_retrieval.py) | Compares retrieval performance before and after normalization. |
| [compliance_copilot/](compliance_copilot/) | Contains the core auditing implementation. |

---

## 📈 **Results & Key Findings**

The final RAG pipeline was evaluated using Qwen3-4B on 50 synthetic software requirements.

| Metric | Result |
| --- | --- |
| Clause retrieval accuracy | 50/50 (100%) |
| Citation accuracy | 48/50 (96%) |
| Compliance verdict accuracy | 37/50 (74%) |
| Gap detection F1-score | 0.81 |
| Partial compliance recall | 1/10 (10%) |

The system successfully retrieved the correct regulatory clause for every benchmark requirement. However, it incorrectly classified 13 requirements, with Partial compliance being the most challenging category. Error analysis also identified five false passes.

These results indicate that compliance reasoning remains a greater challenge than regulatory retrieval.

Demographic fairness metrics were not applicable because the dataset evaluates software requirements rather than individuals. Instead, evaluation focused on consistency across compliance categories and evidence traceability.

The hosted application uses Claude Haiku 5.5, while these benchmark results were measured using Qwen3-4B.

**Sources**:

- [RAG Quality Check](https://github.com/Break-Through-Tech/Aerospace-1C-compliance-copilot/blob/main/docs/rag-quality-check.md)
- [Final Benchmark Results](https://github.com/Break-Through-Tech/Aerospace-1C-compliance-copilot/blob/main/outputs/rag/audit-results.json)
- Aerospace 1C Final Presentation, evaluation slide.

---
## 💬 **Discussion and Reflection**

Regulatory preprocessing and semantic retrieval worked well, resulting in strong retrieval and citation performance. Structured validation also improved the transparency of audit outputs.

However, the model struggled to identify Partial compliance because regulatory clauses can contain multiple mandatory obligations. Retrieving the correct clause did not always guarantee correct interpretation.

The project demonstrated the importance of data quality, detailed benchmark evaluation, error analysis, and human oversight when developing AI systems for safety-critical applications.

---

## 🚀 **Next Steps**

- Improve Partial compliance classification by evaluating individual regulatory obligations.
- Refine prompts and validation methods to reduce false passes.
- Expand the benchmark using more diverse and real-world software requirements.
- Develop an independent test dataset to evaluate generalization.
- Explore alternative language models, hybrid retrieval, and improved reranking.
- Conduct further controlled comparisons between the Baseline and Agent.

---

## 📝 **License**

Project licensing is pending confirmation from the Challenge Advisor.

---

## 📄 **References**

- [NASA NPR 7150.2D – Software Engineering Requirements](https://nodis3.gsfc.nasa.gov/displayDir.cfm?Internal_ID=N_PR_7150_002D_&page_name=main&search_term=software%20engineering)
- [Qwen3-4B Model Documentation](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [RAG Pipeline Documentation](https://github.com/Break-Through-Tech/Aerospace-1C-compliance-copilot/blob/main/docs/rag-pipeline.md)
- [Agent Documentation](https://github.com/Break-Through-Tech/Aerospace-1C-compliance-copilot/blob/main/docs/agent-wrapper.md)
- [RAG Quality Check](https://github.com/Break-Through-Tech/Aerospace-1C-compliance-copilot/blob/main/docs/rag-quality-check.md)
- Aerospace 1C. (2026). Compliance Copilot Final Presentation. Break Through Tech AI Studio.


---

##  **Acknowledgements**

We would like to thank firstly Break Through Tech for giving us the opportunity to work on this project. We have all learned so much and broadened our skillset that we will bring with us in our future endeavors. We would also like to thank our Challenge Advisor, Beth Parnell, who helped us immensely with out project. It is impossible to imagine our project having flourished without her guidance and willingness to help. 

# Aerospace 1C - Compliance Copilot
Break Through Tech AI Studio | Fall 2026

An AI-powered first-pass software compliance auditing system that evaluates software requirements against NASA NPR 7150.2D and provides supporting regulatory evidence for each verdict.

[Live Application Demo](https://breakthroughtech-compliance-copilot.vercel.app/)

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

## **Local Setup**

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

Compliance Copilot was developed by the Aerospace 1C team as part of the Fall 2026 Break Through Tech AI Studio program.

Software compliance auditing in aerospace requires experienced engineers to manually review software requirements against regulatory standards. This process can be time-consuming, difficult to scale, and dependent on the availability of experienced reviewers. In safety-critical environments, overlooked compliance gaps can also introduce significant risks.

Our objective was to develop an AI-powered system that automates the first pass of software compliance auditing against NASA NPR 7150.2D. The system retrieves relevant regulatory clauses, evaluates software requirements, and classifies them as Meets, Partial, or Gap while providing supporting evidence.

Compliance Copilot consists of four main components:

Regulatory Clause Library: A structured collection of 130 mandatory NASA software engineering requirements.

Semantic Search: An embedding-based retrieval system that identifies relevant clauses based on meaning rather than exact keywords.

AI Auditor: A RAG baseline and tool-calling agent that evaluate requirements and generate evidence-based compliance verdicts.

Web Application: An interactive browser-based platform that allows users to submit requirements, review findings, access regulatory citations, and revisit previous audits.

The system aims to reduce manual review efforts, improve consistency, and help engineers identify potential compliance gaps earlier in development. It is designed to assist human reviewers rather than replace professional compliance assessments.

---

 like ""

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
* What would you do differently with more time/resources?
* What additional datasets or techniques would you explore?

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

##  **Acknowledgements**

We would like to thank firstly Break Through Tech for giving us the opportunity to work on this project. We have all learned so much and broadened our skillset that we will bring with us in our future endeavors. We would also like to thank our Challenge Advisor, Beth Parnell, who helped us immensely with out project. It is impossible to imagine our project having flourished without her guidance and willingness to help. 

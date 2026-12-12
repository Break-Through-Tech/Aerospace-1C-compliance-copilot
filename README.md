# Aerospace 1C - Compliance Copilot


## Tool-calling agent

Run `python scripts/run_agent_demo.py` to audit benchmark requirements through model-selected retrieval, checking, and gap-logging tools. See [the agent contract and run instructions](docs/agent-wrapper.md) and [the demonstration notebook](notebooks/Agent_Audit_Demo.ipynb). The agent reuses the validated baseline and exports compatible results plus tool traces.

## RAG audit baseline

Run the structured requirement audit with `python scripts/run_rag_demo.py` after installing `requirements.txt` in Python 3.10 or newer. See [setup, output schema, and validation](docs/rag-pipeline.md) and the [demonstration notebook](notebooks/RAG_Audit_Demo.ipynb). Measured results and remaining errors are in the [quality check](docs/rag-quality-check.md).


---

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Alan Guo         | @weihaog1     |   TBA                                                                       |
| Nam Nguyen       | @bnam2103     |   Implemented FAISS retrieval, caching, batching, API reliability improvements, and supported benchmark evaluation and validation.|
| Shahreen Chowdhury| @ShahreenC   |   Conducted benchmark evaluation research, developed a validation script to compare Baseline and Agent requirement IDs, and supported benchmark testing and troubleshooting.| 
| Meryum Sohail    | @MeryumSohail |    TBA                                                                      |
| Garima Chauhan   | @garimac921   |  • Co-built the 50-requirement ground-truth benchmark with seeded compliance gaps (28 Meets, 10 Partial, 12 Gap) across 44 NPR 7150.2D clauses, used as the team's evaluation set
• Co-Built the precision/recall evaluation harness for clause retrieval and gap detection on the first deterministic RAG pipeline
• Generated the full JSON and Markdown gap reports after caching and batching were integrated; the final pipeline retrieved the correct clause for 50 of 50 requirements and matched the expert verdict on 37 of 50 (74%)
• Co-Led qualitative error analysis of the 13 misclassified requirements: all were reasoning errors on the Partial boundary, not retrieval misses, and 5 wrongly passed a requirement as fully compliant                                                                      |

---

## 🎯 **Project Highlights**


- Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
- Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
- Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
- Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

---

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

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

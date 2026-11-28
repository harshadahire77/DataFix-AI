<div align="center">

<img src="assets/logo.svg" alt="DataFix AI Logo" width="110"/>

# DataFix AI

### Autonomous Data Quality Investigation and Repair System

**Turn unreliable data into trusted data.**

An Agentic AI-powered platform for intelligent data profiling,
repair planning, human-in-the-loop approval, automated data
repair and dataset verification.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

[![Live Demo](https://img.shields.io/badge/Launch-Live_Demo-6366F1?style=for-the-badge)](https://datafix-ai.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/harshadahire77/DataFix-AI)

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Proposed Solution](#proposed-solution)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Agent Responsibilities](#agent-responsibilities)
- [Data Quality Operations](#data-quality-operations)
- [Technology Stack](#technology-stack)
- [Application Dashboard](#application-dashboard)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Example Investigation](#example-investigation)
- [Testing](#testing)
- [Security and Privacy](#security-and-privacy)
- [Deployment](#deployment)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Author](#author)

---

## Project Overview

DataFix AI is an Agentic AI-based data quality investigation
and repair platform designed to automate the process of
identifying, analyzing and resolving common data quality
issues in structured datasets.

The system combines Large Language Models (LLMs),
deterministic data processing, multi-agent orchestration
and human oversight to provide a controlled and transparent
data repair workflow.

Unlike traditional data cleaning scripts, DataFix AI
generates structured repair plans, validates proposed
operations, requests human approval and verifies repaired
datasets before exporting the results.

The application provides a professional interactive
dashboard for monitoring investigations, reviewing repair
plans, visualizing quality improvements and managing
investigation history.

### Live Application

**https://datafix-ai.streamlit.app/**

The public demo supports synthetic datasets and offline
rule-based planning without requiring API credentials.

The full local application supports Gemini-powered
planning, custom CSV uploads and persistent SQLite history.

---

## Problem Statement

Modern data engineering and AI systems depend heavily on
accurate, consistent and reliable data.

However, real-world datasets frequently contain:

- Duplicate records
- Missing values
- Invalid numeric entries
- Inconsistent text formatting
- Incorrect data types
- Prohibited negative values
- Potential statistical outliers

Manual data cleaning is often repetitive, time-consuming
and difficult to scale.

Incorrect cleaning operations can also introduce new errors,
remove valuable information or compromise dataset integrity.

DataFix AI addresses these challenges through an intelligent,
approval-driven investigation and repair workflow.

---

## Proposed Solution

DataFix AI implements a multi-stage architecture in which
specialized agents and deterministic tools work together
to investigate and repair data quality issues.

The workflow is designed around five principles:

1. Investigate data before modifying it.
2. Generate structured and explainable repair plans.
3. Require human approval before executing repairs.
4. Verify dataset integrity after transformations.
5. Preserve the original dataset and export results separately.

The system supports both AI-powered and deterministic
offline planning.

---

## Key Features

| Feature | Description |
|---|---|
| Automated Data Profiling | Identifies common data quality issues and generates structured reports. |
| Gemini-Powered Planning | Uses an LLM to propose repair operations based on dataset profiles and quality rules. |
| Multi-Agent Orchestration | Coordinates investigation stages using LangGraph. |
| Human-in-the-Loop Approval | Requires explicit authorization before executing a repair plan. |
| Dynamic CSV Analysis | Supports user-provided CSV datasets in the local application. |
| Custom Quality Rules | Allows users to configure numeric, non-negative and text normalization rules. |
| Automated Data Repair | Executes approved transformations using deterministic Python tools. |
| Dataset Verification | Checks repaired datasets against the authorized repair plan. |
| Bounded Replanning | Supports additional planning attempts when eligible failures occur. |
| Model Fallback | Tries configured alternative Gemini models for recoverable failures. |
| Offline Planning | Supports rule-based repair planning without an external AI API. |
| Investigation History | Records completed investigations, approvals and outcomes. |
| Interactive Analytics | Visualizes data quality issues and before-and-after comparisons. |
| Verified CSV Export | Exports cleaned datasets after successful verification. |
| Professional Dashboard | Provides a seven-page dark-themed Streamlit workspace. |

---

## System Architecture

```mermaid
flowchart TD
    A[CSV Dataset] --> B[Profiler Agent]
    B --> C[Dataset Quality Profile]
    C --> D[Planning Agent]

    D --> E{Planning Mode}
    E -->|Online| F[Google Gemini]
    E -->|Offline| G[Rule-Based Planner]

    F --> H[Structured Repair Plan]
    G --> H

    H --> I[Plan Validation]

    I -->|Valid| J{Human Approval}
    I -->|Invalid| R{Eligible for Retry?}

    J -->|Approved| K[Repair Agent]
    J -->|Rejected| L[Cancelled Investigation]

    K --> M[Verification Agent]

    M --> N{Verification Passed?}

    N -->|Yes| O[Export Cleaned CSV]
    N -->|No| R

    R -->|Yes| D
    R -->|No| P[Manual Review]

    O --> Q[Investigation History]
    P --> Q
    L --> Q
```

### Architecture Layers

| Layer | Responsibility |
|---|---|
| Presentation Layer | Streamlit dashboard, custom CSS and Plotly visualizations |
| AI Planning Layer | Gemini integration, structured repair planning and offline fallback |
| Orchestration Layer | LangGraph state management, conditional routing and approval interrupts |
| Processing Layer | Pandas-based profiling, cleaning and validation |
| Verification Layer | Post-repair integrity checks and quality reports |
| Persistence Layer | SQLite history for the local application |
| Export Layer | Separate cleaned CSV output |

---

## Agent Responsibilities

### 1. Profiler Agent

Analyzes the original dataset and identifies potential
data quality issues.

Responsibilities:

- Dataset structure analysis
- Missing value detection
- Duplicate record detection
- Invalid numeric value detection
- Negative value detection
- Text inconsistency detection
- Potential outlier detection
- Structured quality profile generation

### 2. Planning Agent

Generates a structured repair plan based on the quality
profile and authorized rules.

The planning stage supports:

- Google Gemini-powered online planning
- Deterministic offline planning
- Structured repair actions
- Repair prioritization
- Unresolved issue reporting
- Alternative model selection
- Bounded replanning

### 3. Human Approval

Acts as a control point between planning and execution.

Users can:

- Inspect proposed repair actions
- Review transformation reasons
- Examine unresolved issues
- Approve a repair plan
- Reject and cancel an investigation

No repair operations are executed without authorization.

### 4. Repair Agent

Executes approved data cleaning operations using
allowlisted deterministic tools.

Each repair attempt starts from the original dataset
rather than repeatedly modifying previously repaired data.

### 5. Verification Agent

Checks whether the repaired dataset satisfies the approved
repair plan and configured quality rules.

The verification stage checks:

- Remaining duplicate records
- Invalid numeric values
- Prohibited negative values
- Numeric data types
- Text formatting consistency
- Dataset transformation integrity

If verification fails, the workflow may perform bounded
replanning or stop for manual review.

### 6. Export Stage

Exports the repaired dataset only after successful
verification and human authorization.

---

## Data Quality Operations

| Operation | Behavior |
|---|---|
| Duplicate Removal | Removes exact duplicate records. |
| Numeric Conversion | Converts configured columns to numeric types. |
| Invalid Numeric Handling | Converts invalid numeric entries to missing values. |
| Negative Value Handling | Invalidates negative values in configured non-negative columns. |
| Text Normalization | Trims whitespace and standardizes text to title case. |
| Missing Value Detection | Identifies and reports missing information. |
| Outlier Detection | Flags potential statistical outliers for manual review. |
| Protected Columns | Restricts transformations on detected identifier and sensitive-format columns. |

### Data Integrity Principles

- Original datasets remain unchanged.
- Only authorized repair operations are executed.
- Missing values are not automatically imputed.
- Potential outliers are not automatically removed.
- Identifier formatting is protected by column detection
  and validation rules.
- Export is blocked if verification fails.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini | LLM-powered repair planning |
| LangChain | LLM integration and structured output |
| LangGraph | Multi-agent workflow orchestration |
| Pandas | Data analysis and transformations |
| Pydantic | Structured repair plan validation |
| SQLite | Persistent local investigation history |
| Streamlit | Interactive web application |
| Plotly | Data visualization and analytics |
| CSS | Custom dashboard styling |
| Pytest | Automated testing |
| Git and GitHub | Version control |
| Streamlit Community Cloud | Public demo hosting |

---

## Application Dashboard

DataFix AI provides a unified professional dashboard with
seven dedicated workspace pages.

| Page | Functionality |
|---|---|
| Overview | Dataset metrics, quality analytics and investigation statistics |
| Datasets | Dataset preview, CSV loading and quality rule configuration |
| AI Investigation | Agent status, planning attempts and execution events |
| Repair Center | Proposed repair plans and human approval controls |
| Verification | Before-and-after reports and cleaned CSV downloads |
| History | Previous investigations and recorded outcomes |
| Settings | Operating modes, model configuration and storage information |

### Application Screenshots

Explore the complete interface through the
[Live Application](https://datafix-ai.streamlit.app/).

<!--
Add screenshots after uploading the actual image files to
docs/screenshots/ in the GitHub repository.

### Data Quality Overview
![Overview](docs/screenshots/overview.png)

### Dataset Workspace
![Datasets](docs/screenshots/datasets.png)

### AI Agent Mission Control
![Mission Control](docs/screenshots/mission-control.png)

### Repair Center
![Repair Center](docs/screenshots/repair-center.png)

### Verification Reports
![Verification](docs/screenshots/verification.png)

### Investigation History
![History](docs/screenshots/history.png)

### Workspace Settings
![Settings](docs/screenshots/settings.png)
-->

---

## Project Structure

```text
DataFix-AI/
│
├── agents/                  # Specialized agent modules
│   ├── profiler_agent.py
│   ├── planner_agent.py
│   ├── offline_planner.py
│   ├── repair_agent.py
│   └── verifier_agent.py
│
├── tools/                   # Deterministic data tools
│   ├── profiling_tools.py
│   ├── cleaning_tools.py
│   ├── validation_tools.py
│   └── rule_tools.py
│
├── workflow/                # LangGraph orchestration
│   ├── state.py
│   └── graph.py
│
├── database/                # Investigation memory
│   └── memory.py
│
├── assets/                  # Application branding
│   ├── logo.svg
│   └── style.css
│
├── data/                    # Synthetic datasets
│   └── sample.csv
│
├── tests/                   # Automated test suite
│
├── .streamlit/
│   └── config.toml
│
├── app.py                   # Full professional dashboard
├── demo_app.py              # Public demo entry point
├── main.py                  # Command-line application
├── config.py                # Gemini configuration
├── test_llm.py              # LLM connectivity testing
├── test_offline.py          # Offline workflow testing
├── requirements.txt         # Python dependencies
├── .env.example             # Environment template
├── .gitignore               # Git exclusion rules
└── README.md                # Project documentation
```

---

## Installation and Setup

### Prerequisites

- Python 3.13 recommended
- Git
- pip
- Google Gemini API key for online planning only

### 1. Clone the Repository

```bash
git clone https://github.com/harshadahire77/DataFix-AI.git

cd DataFix-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure Environment Variables

For offline usage, a Gemini API key is not required.

For online planning, create a `.env` file in the root
directory with the following configuration:

```env
GOOGLE_API_KEY=your_google_api_key

GEMINI_MODEL=your_available_gemini_model

GEMINI_FALLBACK_MODELS=

GEMINI_TIMEOUT=25

DATAFIX_ALLOW_OFFLINE_FALLBACK=false
```

Replace the model placeholder with a Gemini model available
to your API account.

Optional fallback models can be supplied as a
comma-separated list.

Set `DATAFIX_ALLOW_OFFLINE_FALLBACK=true` to enable
deterministic fallback when eligible model failures occur.

Get an API key from:

https://aistudio.google.com/apikey

Never commit your actual `.env` file or API credentials.

---

## Running the Application

### Full Professional Dashboard

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open:

http://localhost:8501

The local application supports:

- Custom CSV uploads
- Gemini-powered online planning
- Offline rule-based planning
- Human approval
- Dataset repair and verification
- SQLite investigation history
- Cleaned CSV downloads

### Public Demo

```bash
python -m streamlit run demo_app.py
```

The public demo uses the same professional interface
with restricted functionality.

| Feature | Local Application | Public Demo |
|---|---|---|
| Professional Dashboard | Yes | Yes |
| Custom CSV Upload | Yes | No |
| Gemini Planning | Yes | No |
| Offline Planning | Yes | Yes |
| Human Approval | Yes | Yes |
| Dataset Repair | Yes | Yes |
| Verification Reports | Yes | Yes |
| CSV Download | Yes | Yes |
| History | SQLite | Session Memory |
| API Credentials | Required for online mode | Not required |

### Command-Line Interface

Run an offline investigation:

```bash
python main.py --offline
```

Run a Gemini-powered investigation:

```bash
python main.py
```

View investigation history:

```bash
python main.py --history
```

View investigation statistics:

```bash
python main.py --stats
```

Retrieve a specific investigation:

```bash
python main.py --run-id YOUR_RUN_ID
```

The CLI uses the included sample dataset.

---

## Example Investigation

The included synthetic sample dataset contains common
quality issues such as duplicate records, missing values,
invalid numeric entries and inconsistent city formatting.

### Expected Results

The following illustrates the expected outcome when the
default sample rules are applied successfully.

| Quality Metric | Before Repair | After Repair |
|---|---:|---:|
| Total Records | 10 | 9 |
| Duplicate Records | 1 | 0 |
| Invalid Numeric Values | 1 | 0 |
| Prohibited Negative Values | 1 | 0 |
| Missing Values | 2 | 4 |

Missing values increase because invalid numeric and
negative values are converted to missing information
rather than being replaced with invented values.

Potential outliers remain available for manual review.

These are illustrative expected results for the sample
dataset, not a general performance benchmark.

---

## Testing

DataFix AI includes automated testing for core
data processing and workflow components.

Testing areas include:

- Data profiling
- Data cleaning
- Quality rule generation
- Repair action validation
- Planner behavior
- Workflow execution
- Human approval safeguards
- Dataset verification
- SQLite investigation history

Run the complete automated test suite:

```bash
python -m pytest tests/ -v
```

Generate a code coverage report:

```bash
python -m pytest tests/ \
  --cov=agents \
  --cov=tools \
  --cov=workflow \
  --cov=database \
  --cov-report=term-missing
```

Windows PowerShell:

```powershell
python -m pytest tests/ --cov=agents --cov=tools --cov=workflow --cov=database --cov-report=term-missing
```

Verify installed dependencies:

```bash
python -m pip check
```

---

## Security and Privacy

DataFix AI incorporates several application-level
safeguards to support controlled data repair.

- Environment-based API credential management
- Allowlisted repair operations
- Structured repair plan validation
- Explicit human approval before execution
- Protected column detection
- Original dataset preservation
- Bounded planning retries
- Verification before CSV export
- Public demo restricted to synthetic data
- Session-based public investigation history
- No external LLM calls in public demo mode

Online planning may send dataset profile information,
including some text values, to the configured AI provider.

Avoid using sensitive datasets in online mode.

The local application is intended for a single-user
development environment and should not be publicly
exposed without additional authentication and
multi-user privacy safeguards.

---

## Deployment

The restricted public demonstration is hosted using
Streamlit Community Cloud.

### Live Website

https://datafix-ai.streamlit.app/

### Deployment Configuration

| Setting | Value |
|---|---|
| Repository | harshadahire77/DataFix-AI |
| Branch | main |
| Entry Point | demo_app.py |
| Dependencies | requirements.txt |
| Planning Mode | Offline |
| API Secrets | Not required |

The public demo reuses `app.py` through its dedicated
entry point, allowing both application versions to
maintain a consistent user interface.

---

## Limitations

- Currently designed for structured CSV datasets.
- AI-generated plans require validation and human approval.
- Online planning depends on Gemini availability and API limits.
- Missing values require manual review.
- Potential outliers are reported rather than automatically removed.
- Workflow checkpoints are stored in memory.
- Public demo history is not permanently retained.
- Quality verification does not guarantee complete semantic
  or business correctness.

---

## Future Enhancements

Potential improvements for future versions:

- Excel and JSON dataset support
- Database connectivity
- Advanced schema validation
- Configurable missing value imputation strategies
- Data quality scoring
- Automated PDF quality reports
- Persistent workflow checkpointing
- Real-time agent event streaming
- User authentication
- Multi-user workspace management
- REST API integration
- Docker containerization
- CI/CD automation
- Scheduled data quality monitoring

---

## Author

**Harshada Ahire**

Interested in Artificial Intelligence, Agentic AI,
Generative AI, Machine Learning and Data Engineering.

[![GitHub](https://img.shields.io/badge/GitHub-harshadahire77-181717?style=for-the-badge&logo=github)](https://github.com/harshadahire77)

---

## Feedback

Feedback, suggestions and improvement ideas are welcome.

For questions or issues, please use the
[GitHub Issues](https://github.com/harshadahire77/DataFix-AI/issues)
section.

---

<div align="center">

<img src="assets/logo.svg" alt="DataFix AI" width="55"/>

### DataFix AI

**Investigate • Repair • Verify**

Building intelligent solutions for reliable data.

⭐ If you find this project interesting, consider starring
the repository.

</div>

# You Can't Ship What You Can't Measure: Building a Production-Grade LLM Eval Harness

![GitHub](https://img.shields.io/github/license/DataForScience/ODSC2026)
[![Twitter @data4sci](https://img.shields.io/twitter/follow/data4sci)](https://twitter.com/intent/follow?screen_name=data4sci)
![GitHub top language](https://img.shields.io/github/languages/top/DataForScience/ODSC2026)
![GitHub repo size](https://img.shields.io/github/repo-size/DataForScience/ODSC2026)
![GitHub last commit](https://img.shields.io/github/last-commit/DataForScience/ODSC2026)

[![Data For Science](https://img.shields.io/badge/Data_For_Science-Subscribe-blue)](https://data4sci.substack.com/)
[![Data Science Briefing](https://img.shields.io/badge/Data_Science_Briefing-Subscribe-blue)](https://data4sci.com/newsletter)
[![AI Engineering Cookbook](https://img.shields.io/badge/AI_Engineering_Cookbook-Coming_2027-orange)](https://www.data4sci.com/book/)

### Code and slides to accompany the two hour hands-on workshop by Data For Science at ODSC West.

A prompt edit ships on Friday. Quality drops all week. No test failed because no test exists.

Most teams ship LLM features the same way: tweak a prompt, eyeball a few outputs, decide it "seems better" and deploy. In two hours we build the alternative from first principles: a reusable evaluation harness that every prompt change and model swap routes through, and that tells a real improvement from noise.

The system under test answers questions from [MMLU](https://arxiv.org/abs/2009.03300) (Hendrycks et al., 2021, MIT license) and writes a short rationale for each answer. One small dataset gives two signals: a deterministic ground truth (is the letter right?) and free text to grade (is the explanation sound?). We use four subjects (college mathematics, college physics, econometrics and formal logic) and 200 questions. The system under test is `gpt-4.1-mini` and the judge is `claude-sonnet-5`. The whole workshop costs a few dollars in API calls, and the cached runs in `output/runs/` let you follow every analysis without a key.

## Go deeper: the AI Engineering Cookbook

<a href="https://www.data4sci.com/book/"><img src="https://data4sci.com/assets/book/ai-engineering-cookbook-cover.jpg" alt="Cover of AI Engineering Cookbook by Bruno Gonçalves" width="200" align="right"></a>

This workshop grew into a chapter of the [**AI Engineering Cookbook**](https://www.data4sci.com/book/) (Pearson, coming 2027): eighteen end-to-end recipes for building AI systems that hold up in production.

Each chapter takes one real problem and builds a working solution in Python, with real data, code and an evaluation harness. The eight parts go from a single structured LLM call through RAG, pipelines, tool-using agents and multi-agent systems to self-hosting and fine-tuning. The book is framework-agnostic and everything runs on a laptop.

Evaluation gets its own part. If you enjoyed these two hours, start there:

- **Chapter 7: Eval Harness and Statistical Comparison**, the long form of this workshop
- **Chapter 8: Hallucination Detector for RAG Outputs**

[**Get notified at launch**](https://www.data4sci.com/book/). Pre-order links go out through the [Data Science Briefing](https://data4sci.com/newsletter) newsletter.

## Setup

Install [uv](https://docs.astral.sh/uv/) if you don't have it yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install dependencies and launch Jupyter:

```bash
uv sync
uv run jupyter notebook
```

The notebooks call real model APIs. Export your keys before starting Jupyter:

```bash
export OPENAI_API_KEY=...       # the system under test
export ANTHROPIC_API_KEY=...    # optional, the LLM judge. Falls back to an OpenAI model without it.
```

MMLU is downloaded from [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) on HuggingFace the first time notebook 1 runs and cached under `data/`.

## Schedule (120 minutes)

| Time | # | Notebook | What you build |
|------|---|----------|----------------|
| 0:00 |   | Setup and framing | Environment check. "It seems better" is not a metric |
| 0:10 | 1 | [The Dataset and Splits](1.%20The%20Dataset%20and%20Splits.ipynb) | The MMLU loader, the four kinds of evaluation, why a few hundred curated examples are enough, stratified calibration and regression splits, and the system under test: a versioned prompt with a schema |
| 0:35 | 2 | [Building the Judges](2.%20Building%20the%20Judges.ipynb) | A parallel, cached runner, the deterministic answer judge with a per subject breakdown, and a rubric based LLM judge that scores the rationale on four anchored dimensions |
| 1:10 |   | Break | |
| 1:15 | 3 | [Statistical Rigor and Human Correlation](3.%20Statistical%20Rigor%20and%20Human%20Correlation.ipynb) | Bootstrap confidence intervals, paired differences, the sign test and Wilcoxon, the Holm correction, and judge against human agreement on a spot check sheet |
| 1:45 | 4 | [Regression Suite and Pairwise Comparison](4.%20Regression%20Suite%20and%20Pairwise%20Comparison.ipynb) | Pairwise judging with position randomization, cost and latency as decision columns, and a CLI that compares two configs and flags regressions |
| 1:57 |   | Wrap-up | The production checklist and where to go next |

## Repository layout

```
.
├── 1. The Dataset and Splits.ipynb ... 4. Regression Suite and Pairwise Comparison.ipynb
├── harness.py                 Every function built in the notebooks, collected in one module
├── run_evals.py               CLI regression suite: two configs in, deltas and an exit code out
├── evals.yml                  GitHub Actions workflow that runs the suite on prompt changes
├── configs/                   A config is a prompt file plus a model
│   ├── baseline.json          Prompt v1 on gpt-4.1-mini
│   ├── candidate.json         Prompt v2 on gpt-4.1-mini (the prompt change)
│   └── candidate_model.json   Prompt v1 on gpt-4o-mini (the model swap)
├── prompts/
│   ├── mmlu_v1.0.0.json       Rationale first, then the answer
│   ├── mmlu_v2.0.0.json       Answer first, one sentence rationale
│   └── rationale_rubric_v1.0.0.json  The judge rubric: four dimensions, anchors at 1, 3 and 5
├── data/
│   ├── mmlu_raw.jsonl         The four MMLU subjects as downloaded (442 questions)
│   ├── mmlu_calibration.jsonl 40 questions for designing the rubric and checking the judge
│   ├── mmlu_regression.jsonl  160 held out questions for every ship or revert decision
│   └── human_labels.csv       Placeholder scores for the 20 spot check rationales. Replace with your own
├── output/
│   ├── runs/                  Cached model, judge and pairwise runs, one file per config and split
│   ├── eval_report_v1.json    The baseline report saved by notebook 2
│   └── spot_check.csv         The sheet a human labels in notebook 3
├── slides/                    Slide deck: LLM Eval Harness (Keynote and PDF)
└── d4sci.mplstyle             Matplotlib style used for all figures
```

## The regression suite

Notebook 4 turns the harness into a command line tool. Run it locally or in CI:

```bash
uv run python run_evals.py --baseline configs/baseline.json --candidate configs/candidate.json --judge
uv run python run_evals.py --baseline configs/baseline.json --candidate configs/candidate_model.json
```

It runs both configs on the held out split and reports accuracy with bootstrap confidence intervals, the paired difference with a sign test, per subject and per rubric dimension deltas with a Holm correction, cost, latency, and the questions the candidate won and lost. It exits non-zero when the candidate is significantly worse. Drop `evals.yml` into `.github/workflows/` to block pull requests that touch `prompts/`, `configs/`, the regression split or the harness itself.

<br clear="right">

## Author

<table border="0">
 <tr>
	<td>
	  <img src="data/bgoncalves.png" alt="Bruno Gonçalves" width="150" height="150" style="border-radius: 50%; object-fit: cover;">
	</td>
	<td>
	  <h2>Bruno Gonçalves</h2>
	  <h3>Data For Science, Inc.</h3>
	  <p>
			Web: <a href="http://www.data4sci.com/">www.data4sci.com</a><br>
			Twitter/X: <a href="https://twitter.com/bgoncalves">@bgoncalves</a><br>
			LinkedIn: <a href="https://www.linkedin.com/in/bmtgoncalves/">@bmtgoncalves</a><br>
			Email: <a href="info@data4sci.com">info@data4sci.com</a><br>
			Schedule a Call: <a href="https://data4sci.com/call">https://data4sci.com/call</a>
	  </p>
	</td>
 </tr>
</table>

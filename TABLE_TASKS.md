# Table Tasks

Tasks tested in the six papers in [PAPERS.md](PAPERS.md), and how well they are solved. The goal is to find tasks with very bad results that we could work on.

## How to read this

The examples use these two small tables:

**Sales**

| Store | City | Category | 2023 | 2024 | Change |
|---|---|---|---|---|---|
| A | Pune | Food | 40 | 50 | 10 |
| B | Delhi | Food | 60 | 90 | 30 |
| C | Pune | Toys | 30 | 20 | -10 |

**Managers**

| City | Manager |
|---|---|
| Pune | Asha |
| Delhi | Ravi |

**Level** is based on the best result among the six papers: Very weak (below 20), Weak (20 to 50), Medium (50 to 80), Good (above 80). "No score" means the papers mention the task but don't measure it separately.

Results are accuracy (%) unless stated. Papers use different models, datasets and metrics, so treat the levels as a guide, not a ranking of papers.

## 1. Finding cells

| Task | Example | Papers | Best result | Level |
|---|---|---|---|---|
| Lookup (cell selection) | What were store B's 2024 sales? → 90 | TableLoRA, DeepTable, GRAB, TAPAS | GRAB 80.7–95.5 F1; DeepTable 61.3; TableLoRA 56.6 | Good |
| Find a value's position | Where is "Toys"? → row 3, column 3 | DiVA-Former | 71.6 | Medium |
| Read a cell by position | What is in row 2, column 4? → 60 | DiVA-Former | 85.3 ROUGE-L | Good |
| Read a whole row or column | List column 2 → Pune, Delhi, Pune | DiVA-Former | 76.2 ROUGE-L | Medium |
| Table size | How many rows and columns? → 3 and 6 | DiVA-Former | 79.1 ROUGE-L | Medium |

## 2. Comparing and ranking

| Task | Example | Papers | Best result | Level |
|---|---|---|---|---|
| Maximum value | What is the highest 2024 sales value? → 90 | GRAB | 79.1–93.8 F1 | Good |
| Argmax / argmin | Which store sold the most in 2024? → B | TableLoRA, DeepTable | TableLoRA 37.2; DeepTable 30.4 (argmax only) | **Weak** |
| Compare two items | Did A or C sell more in 2023? → A | DeepTable | 41.4 (larger), 44.0 (smaller) | **Weak** |
| Opposite (flip the sign) | By how much did store C's sales fall? → 10 | TableLoRA, DeepTable | DeepTable 51.5; TableLoRA 40.7 | Medium |

## 3. Calculating

| Task | Example | Papers | Best result | Level |
|---|---|---|---|---|
| Sum | What were total 2024 sales? → 160 | TableLoRA, DeepTable, TAPAS | **0.0** in TableLoRA and DeepTable; TAPAS gives no separate score | **Very weak** |
| Division / ratio | What is A's 2024 sales divided by its 2023 sales? → 1.25 | TableLoRA, DeepTable | **0.0** in both | **Very weak** |
| Difference | How much more did A sell than C in 2024? → 30 | TableLoRA, DeepTable | DeepTable 8.1; TableLoRA 5.4. TAPAS can't do it | **Very weak** |
| Average, no filter | What were average 2023 sales? → 43.3 | GRAB, TAPAS | GRAB **1.2** F1; TAPAS gives no separate score | **Very weak** |
| Average, with filter | What were average 2023 sales in Pune? → 35 | GRAB, TAPAS | GRAB 15.2–41.0 F1; TAPAS gives no separate score | **Weak** |
| Count | How many stores are in Pune? → 2 | GRAB, TAPAS | TAPAS 66.5; GRAB 54.3–57.1 F1 | Medium |
| Group-by | Highest 2024 sales in each city? → Pune 50, Delhi 90 | GRAB | 38.8–72.6 F1 | Medium |
| Multi-step arithmetic | By what % did total sales grow? → 23.1% | Fortune, GRAB, DiVA-Former | TabMWP: DiVA-Former 92.0, GRAB 87.0; FinQA: Fortune 84.2 | Good |
| Nested aggregation | How many stores sold above the 2024 average? → 1 | TAPAS (as a limitation) | TAPAS can't do it | No score |

## 4. Different kinds of tables

| Task | Example | Papers | Best result | Level |
|---|---|---|---|---|
| Questions on flat tables | Any question on the Sales table | All six | WikiTQ: Fortune 87.5; DiVA-Former 60.9; DeepTable 59.5; GRAB 58.3; TableLoRA 53.5; TAPAS 48.8 | Good |
| Questions on hierarchical headers | "2023" and "2024" sit under a "Sales" header | TableLoRA, DeepTable, GRAB, DiVA-Former, Fortune | HiTab: Fortune 89.8; GRAB 74.5; DeepTable 73.4; DiVA-Former 70.5; TableLoRA 58.6 | Good |
| Complex layouts | Nested or irregular table layouts | GRAB | HCTQA 86.4 F1 | Good |
| Joining tables | Who manages the city with the highest 2024 sales? → Ravi | GRAB | TQA-Bench 91.3 (multiple choice) | Good |
| Multi-hop over several tables | Several linked steps across tables | GRAB, Fortune | MultiHiertt: Fortune 68.4, GRAB 21.6; MMQA: GRAB 31.1 | Medium (**weak** on MMQA) |
| Table plus text | The answer needs the table and a paragraph | DiVA-Former, GRAB | TAT-QA: DiVA-Former 78.0 ROUGE-L; SciTaT: GRAB 26.2 exact match | Medium (**weak** on SciTaT) |

## 5. Checking and generating

| Task | Example | Papers | Best result | Level |
|---|---|---|---|---|
| Fact checking | "Store B sold more than A in 2024" → True | TableLoRA, DeepTable, GRAB, DiVA-Former, Fortune | TabFact: Fortune 95.1; DeepTable 84.4; GRAB 84.3; TableLoRA 84.0; DiVA-Former 79.1 | Good |
| Follow-up questions | "Which stores are in Pune?" then "Which of these sells toys?" → C | TAPAS | 67.2 per question; 40.4 for whole conversations | Medium |
| Full-sentence answers | "Store B had the highest 2024 sales, with 90." | TableLoRA, DeepTable, DiVA-Former | FeTaQA: DeepTable 32.8 BLEU; DiVA-Former 50.4 ROUGE-L | Not rated |
| Table to text | Write a short summary of the Sales table | DiVA-Former | WikiBio 35.5, RotoWire 18.7 ROUGE-L | Not rated |
| Answer is a table | Return all Food stores with their 2024 sales | GRAB | Exact table match: Atis 79.1, GeoQuery 51.8, Spider 36.9 | Medium (**weak** on Spider) |
| Text-to-SQL | "Stores in Pune" → `SELECT Store FROM Sales WHERE City = 'Pune'` | GRAB | Spider 72.5 | Medium |
| Mixed complex questions | Questions of many types and domains | Fortune | TableBench 47.2 | **Weak** |
| Answer needs text editing | Give the city as a short code → PUN | TAPAS (as a limitation) | 16% of the WikiTQ errors checked | No score |
| Time comparison | Which country had the most cities founded in the 1830s? | TAPAS (as a limitation) | 10% of the WikiTQ errors checked | No score |

BLEU and ROUGE-L measure word overlap with a reference text, so sentence-writing tasks aren't given a level.

## Where the results are very bad

| Priority | Task | Why it is interesting |
|---|---|---|
| 1 | Sum and division | 0% in both TableLoRA and DeepTable |
| 2 | Difference | At most 8.1%, and outside what TAPAS can do |
| 3 | Average | 1.2 F1 with no filter in GRAB, the same as without GRAB |
| 4 | Argmax / argmin and comparing two items | About 45% at best, although no calculation is needed |
| 5 | Multi-hop, and table plus text | 31.1 on MMQA and 26.2 on SciTaT |

**Main pattern:** TableLoRA, DeepTable and GRAB help the LLM *find* the right cells, but the LLM still has to *calculate* by itself, and that is where they fail.

**Check before choosing arithmetic as the topic:**

- **Fortune partly solves it already.** It passes the calculation to a spreadsheet engine and reaches 84.2 on FinQA. It doesn't report sum, division, difference or average separately, so we don't know how it does on each one.
- **The 0% groups are small.** DeepTable tested 76 division, 56 difference and 22 sum questions, all from HiTab with one older 7B model. A newer model may score higher.

**Possible direction:** combine a structure method (to find the cells) with an execution method like Fortune's (to calculate). None of the six papers tests this combination.

## Tasks to add later

Tasks not covered by these six papers will go here.

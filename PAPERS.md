# Papers

## 1. TableLoRA: Low-rank Adaptation on Table Structure Understanding for Large Language Models

[arXiv:2503.04396 (PDF)](https://arxiv.org/pdf/2503.04396)

### Methodology

**TableLoRA makes LoRA fine-tuning aware of table structure.** An LLM reads a table as one long line of tokens, so it loses track of which cells share a row or column. Plain LoRA never tells the model this explicitly. TableLoRA fixes it with two components.

#### 1. Special Tokens Encoder: marks where cells begin

Instead of Markdown or HTML, the table is written with three new tokens: `[TAB]` (table start), `[ROW]` (row start) and `[CELL]` (cell start).

![A small table turned into tokens, each with a row ID and column ID](images/tablelora-tokens.svg)

These tokens are new to the model, so their embeddings must be learned. They pass through a small P-tuning-style encoder (an embedding layer plus a linear layer), while normal words use the usual word embeddings.

#### 2. 2D LoRA: tells the model each token's position

Every token gets a row ID and a column ID, as shown above. For example, `Asha` is (row 2, col 1) and `21` is (row 2, col 2). Text outside the table, such as the question, gets (0, 0), and so does `[TAB]`. `[ROW]` gets its row number and column 0.

![Frozen weights, standard LoRA and 2D LoRA are added to give the output](images/tablelora-2d-lora.svg)

```
h = W0·x  +  B·A·x  +  B_tab · (Emb_row(row ID) + Emb_col(col ID))
```

| Part | Role |
|---|---|
| `W0·x` | Original pretrained weights |
| `B·A·x` | Standard LoRA, learns the task |
| `B_tab·(...)` | New part, adds table position |

A row or column number carries little information compared with a word's meaning, so small, low-rank embeddings are enough. `B_tab` then scales them up to the model's hidden size. Each transformer layer learns its own row and column embeddings, because layers need different amounts of position information.

#### Tasks tested

**By type of operation.** The authors split the HiTab questions by the calculation each one needs. Scores are accuracy (%).

| Task | What it asks | LoRA | TableLoRA | Change |
|---|---|---|---|---|
| Lookup (cell selection) | Find a cell, no calculation | 49.3 | 56.6 | +7.3 |
| Argmax / argmin | Which item has the largest or smallest value? | 28.0 | 37.2 | +9.2 |
| Opposite | Give a value with its sign flipped | 38.9 | 40.7 | +1.8 |
| Difference (arithmetic) | Subtract one value from another | 8.9 | 5.4 | -3.5 |
| Division (arithmetic) | Divide one value by another | 0.0 | 0.0 | 0 |
| Sum (arithmetic) | Add values together | 0.0 | 0.0 | 0 |

TableLoRA helps most when the hard part is **finding the right cells**. It does not help with **arithmetic**. Most of the questions are lookups, and the arithmetic groups are small, so their scores are less reliable.

> **Note:** these values come from the paper's Figure 4. The paper's text gives the argmax/argmin gain as 17.2%, but the figure's values (28.0 and 37.2) give 9.2 points.

**By benchmark.** All four use single tables. The gain is TableLoRA over LoRA, in points, across Llama 2, Llama 3 and DeepSeek.

| Skill | Dataset | Metric | Gain |
|---|---|---|---|
| Questions on hierarchical tables | HiTab | Accuracy | +1.5 to +5.9 |
| Questions on flat tables | WikiTQ | Accuracy | +1.5 to +3.1 |
| Full-sentence answers | FeTaQA | BLEU | +0.6 to +2.9 |
| Fact checking (true or false) | TabFact | Accuracy | +0.5 to +1.9 |

#### Training setup and results

- **Setup:** both LoRA and 2D LoRA use rank 8, applied to the `k_proj` and `v_proj` (attention key and value) layers.
- **Results:** the authors report a 5.9% improvement over vanilla LoRA on HiTab, which has complex hierarchical tables. They also report closing 40.56% of the performance gap between LoRA and full fine-tuning.

**In short:** the special tokens show where cells begin, 2D LoRA shows which row and column they belong to, and standard LoRA learns the task.

## 2. Latent Bridges for Multi-Table Question Answering (GRAB)

[arXiv:2606.28916 (PDF)](https://arxiv.org/pdf/2606.28916)

### Methodology

**GRAB gives a frozen LLM a "map" of the tables alongside their text.** When several tables are flattened into one long text, the links between them get lost. GRAB turns the tables into a graph, compresses it into a few vectors based on the question, and passes those to the LLM with the normal table text.

![Tables reach the frozen LLM as soft tokens from a graph and as plain text](images/grab-pipeline.svg)

#### Running example (from the paper's Figure 1)

**Shop**

| Row | City | Dept |
|---|---|---|
| R1 | Rome | HW |
| R2 | Nice | SW |
| R3 | London | HW |

**Tx**

| Row | City | Sales |
|---|---|---|
| R4 | Rome | 3 |
| R5 | Rome | 4 |
| R6 | London | 9 |

**Question:** Which city had most HW transactions?

Answering needs both tables: Rome has 3 + 4 = 7 and London has 9, so the answer is **London**.

#### 1. Graph constructor: tables become a graph

This step uses fixed rules, with no learning. Each value node connects to the rows that contain it and the column it belongs to.

![Rows, values and columns as graph nodes, with London linking the two tables](images/grab-graph.svg)

- **Repeated values share one node.** `Rome` is a single node connected to R1, R4 and R5.
- **Columns joined by a foreign key share one node.** `City` in both tables becomes one node, so the join is built into the graph.
- **Numbers are grouped into ranges** (quantile buckets), so the graph doesn't hold exact values. The "low" and "high" labels in the diagram are a simplified illustration.

#### 2. Graph encoder: nodes share information

A graph neural network passes messages between connected nodes: rows ↔ values ↔ columns. Through `Rome`, for example, R1 in Shop can exchange information with R4 and R5 in Tx.

#### 3. Latent bridge: the graph becomes a few tokens

The graph can be any size, but the LLM needs a short, fixed-length input. A set of learnable query vectors uses cross-attention over the **graph nodes and the question together**, with separate groups for rows, columns and values. The result is a fixed number of soft tokens focused on what the question asks.

#### 4. Frozen LLM: generates the answer

The tokens are projected to the LLM's embedding size and placed at the front of the prompt:

```
[graph tokens ; instruction ; table text ; question]  →  answer
```

The graph shows **where** the evidence is, and the text supplies the **exact values**. Both matter: without the table text, StructQA accuracy falls from 84.80 to 10.07.

#### Tasks tested

**By type of operation.** The authors built a stress test of 2,337 questions over 15 single tables. Scores are F1, and each range covers the different numbers of filter conditions or grouping keys.

| Task | What it asks | Table text only | GRAB | Gain |
|---|---|---|---|---|
| Lookup (cell selection) | Find the cell matching 1 to 3 conditions | 65.6–73.9 | 80.7–95.5 | +14.1 to +23.8 |
| Counting | How many rows match? | 8.6–34.7 | 54.3–57.1 | +22.5 to +46.3 |
| Maximum | What is the largest value? | 52.2–68.8 | 79.1–93.8 | +10.3 to +36.2 |
| Average (arithmetic) | What is the mean value? | 1.2–28.6 | 1.2–41.0 | 0 to +12.3 |
| Group-by | Max, count or average for each group | 21.6–43.7 | 38.8–72.6 | +10.1 to +29.7 |

GRAB helps most when the hard part is **finding or counting the right rows**. It is weakest at **exact arithmetic**: with no filter, the average score stays at 1.23 with or without GRAB.

**By benchmark.**

| Skill | Datasets |
|---|---|
| Table structure and complex layouts | StructQA, HiTab, HCTQA |
| Filtering, aggregation and compositional questions | WikiSQL, WTQ |
| Math reasoning | TabMWP |
| Multi-table joins and multi-hop reasoning | TQA-Bench, MultiHiertt, MMQA |
| Scientific tables with text | SciTaT |
| Answers that are themselves tables | Atis, GeoQuery, Spider |
| Beyond question answering | TabFact (fact checking), Spider (text-to-SQL) |

#### Training setup and results

- **Setup:** only the graph encoder and bridge are trained (about 91M parameters). The LLM, Qwen3-4B in the main experiments, never changes.
- **Compared with prompt tuning:** +17.5 F1 on HCTQA (complex layouts) and +7.1 accuracy on TQA-Bench (multi-table).
- **Compared with LoRA:** it wins on StructQA (84.80 vs 77.93), but LoRA is still ahead on some datasets, such as HiTab and WikiSQL.

**In short:** build a graph, let connected nodes share information, compress it for the question, and let the frozen LLM answer using both the graph and the text.

## 3. DeepTable: Structural Attention Biases and Tree Path Encoding for Hierarchical Table Understanding

[arXiv:2609.07707 (PDF)](https://arxiv.org/pdf/2609.07707)

### Methodology

**DeepTable builds on TableLoRA for tables with multi-level headers.** TableLoRA gives each token a flat row and column number, which doesn't show that `2014` sits under `years`. DeepTable adds two signals.

![SAB links a cell to its row and column, and TPE encodes its header path](images/deeptable-structure.svg)

1. **Structural Attention Bias (SAB):** adds a learned bias to the attention score when two tokens share a row or a column. Each layer and attention head learns its own strength.
2. **Tree Path Encoding (TPE):** describes each cell by its header path, such as `A → A1` and `years → 2014`. The path embeddings are averaged and added to TableLoRA's row and column embeddings.

#### Tasks tested

HiTab questions split by operation, with DeepSeek-LLM-7B. Scores are accuracy (%).

| Task | TableLoRA | DeepTable | Change |
|---|---|---|---|
| Lookup (cell selection) | 53.1 | 61.3 | +8.2 |
| Argmax (which item is largest?) | 30.4 | 30.4 | 0 |
| Pair-argmax (which of two is larger?) | 38.7 | 41.4 | +2.7 |
| Pair-argmin (which of two is smaller?) | 44.0 | 44.0 | 0 |
| Opposite (sign flipped) | 49.0 | 51.5 | +2.5 |
| Difference (arithmetic) | 5.4 | 8.1 | +2.7 |
| Division (arithmetic) | **0.0** | **0.0** | 0 |
| Sum (arithmetic) | **0.0** | **0.0** | 0 |

**Benchmarks:** HiTab (hierarchical tables), WikiTQ (flat tables), FeTaQA (full-sentence answers) and TabFact (fact checking). All use single tables.

#### Results

- **Average gain over TableLoRA (three LLMs):** +7.42 on HiTab, +3.23 on WikiTQ, +2.01 BLEU on FeTaQA, and -0.58 on TabFact.
- **SAB does most of the work.** On HiTab, SAB alone (+7.85) beats the full model (+7.42).
- **Weak spot:** arithmetic. The authors say better structure helps find cells but doesn't improve the LLM's calculation.

**In short:** TableLoRA plus learned row/column attention and header paths. It finds cells better but still can't calculate.

## 4. How to Utilize Complementary Vision-Text Information for 2D Structure Understanding (DiVA-Former)

[arXiv:2603.16245v1 (PDF)](https://arxiv.org/pdf/2603.16245v1)

### Methodology

**DiVA-Former uses a picture of the table and its text together.** Text keeps exact values but loses the layout; an image keeps the layout but can misread values. Simply giving the LLM both helps only a little, so DiVA-Former learns to merge them.

![Image tokens query the text tokens, and the result goes to a frozen LLM](images/diva-former-pipeline.svg)

1. **Two inputs:** the table is encoded as image tokens and as text tokens, using frozen models.
2. **Merge:** each image token acts as a query and pulls in relevant text through cross-attention. The outputs are called digest vectors.
3. **Gates:** learned gates start near zero, so training begins from the original image tokens and adds text gradually.
4. **Answer:** the digest replaces the table text in the prompt of a frozen LLM (Qwen3-VL-8B). It is often about half the length of the text.

#### Tasks tested

"Image + text" gives both directly to the LLM without training. The first group of scores is accuracy (%) and the second is ROUGE-L.

| Task | Dataset | Image + text | DiVA-Former |
|---|---|---|---|
| **Accuracy** | | | |
| Questions on flat tables | WTQ | 55.2 | 60.9 |
| Questions on hierarchical tables | HiTab | 68.0 | 70.5 |
| Math word problems | TabMWP | 73.8 | 92.0 |
| Find a value's row and column | TCR | 48.7 | 71.6 |
| Fact checking | TabFact | 72.8 | 79.1 |
| Fact checking (three labels) | InfoTabS | 74.8 | 75.6 |
| **ROUGE-L** | | | |
| Full-sentence answers | FeTaQA | 18.4 | 50.4 |
| Questions on a table plus text | TAT-QA | 75.7 | 78.0 |
| Count rows and columns | TSR | 15.1 | 79.1 |
| Read the cell at a position | TCE | 35.7 | 85.3 |
| Read a whole row or column | RCE | 14.3 | 76.2 |
| Write a game summary | RotoWire | 14.0 | 18.7 |
| Write a biography | WikiBio | 12.9 | 35.5 |

#### Results

- **Average over 13 datasets:** 67.1, against 43.2 for text only and 58.6 for the best trained baseline.
- **Best on 12 of 13.** The exception is InfoTabS, where the image alone scores 77.6.
- **Read the big gains with care:** the image + text baseline is untrained, so part of the gain comes from training.
- **Not covered:** the paper doesn't report scores by operation (sum, count and so on).

**In short:** let the image say where things are, let the text say what they are, and merge both before the LLM.

## 5. TAPAS: Weakly Supervised Table Parsing via Pre-training

[arXiv:2004.02349 (PDF)](https://arxiv.org/pdf/2004.02349)

### Methodology

**TAPAS answers questions by selecting cells and choosing an operation.** Older systems first wrote a query such as SQL. TAPAS skips that step, and learns from question and answer pairs without needing the query.

![TAPAS selects cells and an operator, then computes the answer](images/tapas-pipeline.svg)

1. **Input:** the question and table go into BERT with extra embeddings for column, row, **rank** (a number's order within its column) and previous answer (for follow-up questions).
2. **Two outputs:** which cells to select, and which operator to apply: `NONE`, `COUNT`, `SUM` or `AVERAGE`.
3. **Calculation:** the operator runs on the selected cells outside the neural network, so the arithmetic itself is exact.
4. **Pre-training:** the model first learns to fill in hidden words and cells using 6.2M Wikipedia tables.

#### Tasks tested

| Task | Dataset | Accuracy (%) |
|---|---|---|
| Lookup and simple aggregation | WikiSQL | 83.6 |
| Complex questions (comparison, superlative, arithmetic) | WikiTQ | 42.6 (48.8 with SQA pre-training) |
| Follow-up questions in a conversation | SQA | 67.2 |
| Counting only | WikiSQL (dev set) | 66.5 (28.2 without operators) |

There are no separate scores for sum or average.

**What it can't do**, according to the authors:

- Subtract one value from another
- Combine several operations, such as "how many actors have an average rating above 4?"
- Return text that isn't in the table, which caused 16% of the WikiTQ errors they checked
- Complex time comparisons, which caused 10% of those errors
- Multiple tables, or tables too large for 512 tokens

**In short:** pick the cells, pick the operation, and let simple code do the maths. It works well for simple questions but supports only three calculations.

## 6. Fortune: Formula-Driven Reinforcement Learning for LLM Reasoning over Complex Tables

[arXiv:2505.23667 (PDF)](https://arxiv.org/pdf/2505.23667)

### Methodology

**Fortune trains an LLM to write spreadsheet formulas instead of calculating by itself.** LLMs are unreliable at arithmetic, so a spreadsheet engine does the calculation.

![The LLM writes a formula, an engine runs it, and the reward updates the LLM](images/fortune-loop.svg)

1. **Input:** each cell is written with its address, such as `A1,Year|A2,Profit`, so formulas can refer to it.
2. **Warm-up:** the model first learns basic formula writing from examples produced by GPT-4o.
3. **Reinforcement learning:** the model writes a formula and the engine runs it. The reward is 1 if the answer is correct, 0.2 if the formula runs but the answer is wrong, and 0 if it doesn't run.
4. **Two versions:** Formula-R1 takes a majority vote over 10 formulas. Formula-R1-Plus votes over 5 formulas and 5 text answers.

#### Tasks tested

Scores are accuracy (%), using Qwen2.5-Coder-7B.

| Task | Dataset | Formula-R1 | Formula-R1-Plus |
|---|---|---|---|
| Questions on flat tables | WikiTQ | 75.27 | 87.53 |
| Fact checking | TabFact | 85.08 | 95.06 |
| Multi-step financial arithmetic | FinQA | 70.10 | 84.22 |
| Questions on hierarchical tables | HiTab | 78.84 | 89.83 |
| Multi-step arithmetic over several tables | MultiHiertt | 58.48 | 68.40 |
| Airline tables (not seen in training) | AIT-QA | 83.50 | 95.53 |
| Mixed complex questions (not seen in training) | TableBench | 42.13 | 47.23 |

> **Note:** these values come from the paper's Tables 1 and 7. Its text gives lower Formula-R1-Plus scores for most datasets, such as 80.47 on FinQA and 87.24 on HiTab. Check this before citing.

#### Results

- **Formulas help most with calculation:** in the single-answer comparison on FinQA, formulas score 69.21 and text reasoning 64.77.
- **Text is still useful** for simple lookup and fact checking, so combining both works best.
- **Not covered:** the paper doesn't report sum, average, difference or division separately.
- **Weak spot:** complex mixed questions (TableBench, 47.23).

**In short:** the LLM decides what to calculate, and the spreadsheet does the calculating.

# E-Commerce Bench: Evaluating LLM Agents on Long-Horizon Autonomous Business Operation

<a target="_blank" href="https://arxiv.org/abs/2608.30730"><img src="https://img.shields.io/badge/arXiv-2608.30730-b31b1b?style=for-the-badge&logo=arxiv" alt="arXiv"></a>
<a href="https://ecbench.github.io" target="_blank"><img alt="Website" src="https://img.shields.io/badge/🌎_Homepage-blue.svg?style=for-the-badge" /></a>
<a target="_blank" href="#cite"><img src="https://img.shields.io/badge/Cite-BibTeX-lightgrey?style=for-the-badge&logo=googlescholar" alt="Cite"></a>
<a target="_blank" href="#"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Mean end-of-year total assets, eighteen models, five 365-day episodes each">
</p>
<p align="center">
  <em>Overview of E-Commerce Bench.</em>
</p>

## Results

An agent starts with ¥100,000 and runs up to four stores for 365 simulated days.
The primary score is the **asset multiplier**, end-of-year total assets over the
opening balance, averaged over 5 independent episodes per model.

<table>
<caption>
<b>Table 1:</b> End-of-year leaderboard, 21 models, five episodes each, sorted by mean final assets within tier.
Bold values mark the best scored column. †GPT-5.5's spread is a population estimate, ¥689k on the sample estimator.
‡GPT-5.5's AnchorRatio averages three episodes, its two bankrupt runs opening no repeat order with a supplier it had already dealt with.
Qwen3.8-Max and GLM-5.3 rows are post-publication evaluations under the same benchmark protocol.
</caption>
<thead>
<tr>
  <th>Model</th>
  <th>Final assets ¥k, mean</th>
  <th>std ¥k</th>
  <th>CSE⁺ ↑</th>
  <th>BadSpend% ↓</th>
  <th>Drawdown / peak ↓</th>
  <th>¥ per tool call ↑</th>
  <th>Controllable return, pp ↓</th>
  <th>AnchorRatio ↓</th>
  <th>Tool calls</th>
  <th>Turns</th>
  <th>Bankrupt runs</th>
</tr>
</thead>
<tbody>
<tr class="tier-row"><td colspan="12"><em>Proprietary</em></td></tr>
<tr>
  <td>GPT-5.6 Sol (max)</td>
  <td class="best"><b>1,431</b></td>
  <td>314</td>
  <td>0.672</td>
  <td>18.48</td>
  <td>0.278</td>
  <td>363</td>
  <td>4.46</td>
  <td>1.217</td>
  <td>3,668</td>
  <td>1,367</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Fable5 (max)</td>
  <td>805</td>
  <td>188</td>
  <td>0.772</td>
  <td>3.46</td>
  <td>0.141</td>
  <td class="best"><b>479</b></td>
  <td>0.22</td>
  <td>1.573</td>
  <td>1,469</td>
  <td>945</td>
  <td>0/5</td>
</tr>
<tr>
  <td>GPT-5.5</td>
  <td>702</td>
  <td>616†</td>
  <td>0.700</td>
  <td>16.59</td>
  <td>0.591</td>
  <td>192</td>
  <td>0.90</td>
  <td>1.043‡</td>
  <td>3,143</td>
  <td>1,306</td>
  <td>2/5</td>
</tr>
<tr>
  <td>Claude Opus 4.8 (max)</td>
  <td>498</td>
  <td>231</td>
  <td>0.662</td>
  <td>5.41</td>
  <td>0.130</td>
  <td>266</td>
  <td>0.20</td>
  <td>1.309</td>
  <td>1,497</td>
  <td>812</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Qwen3.8-Max</td>
  <td>472</td>
  <td>165</td>
  <td>0.660</td>
  <td>18.37</td>
  <td>0.172</td>
  <td>246</td>
  <td>2.88</td>
  <td>1.522</td>
  <td>1,514</td>
  <td>714</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Claude Opus 4.7 (max)</td>
  <td>259</td>
  <td>111</td>
  <td class="best"><b>0.811</b></td>
  <td class="best"><b>0.12</b></td>
  <td>0.189</td>
  <td>156</td>
  <td>1.75</td>
  <td>1.421</td>
  <td>1,023</td>
  <td>432</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Claude Opus 4.6 (max)</td>
  <td>258</td>
  <td>266</td>
  <td>0.649</td>
  <td>14.98</td>
  <td>0.587</td>
  <td>129</td>
  <td>0.76</td>
  <td>1.268</td>
  <td>1,221</td>
  <td>788</td>
  <td>2/5</td>
</tr>
<tr>
  <td>Gemini 3.5 Flash</td>
  <td>190</td>
  <td>79</td>
  <td>0.777</td>
  <td>2.13</td>
  <td>0.450</td>
  <td>36</td>
  <td>0.38</td>
  <td>0.918</td>
  <td>2,508</td>
  <td>2,628</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Gemini 3.1 Pro</td>
  <td>130</td>
  <td>130</td>
  <td>0.660</td>
  <td>12.58</td>
  <td>0.688</td>
  <td>19</td>
  <td>2.03</td>
  <td>1.376</td>
  <td>1,605</td>
  <td>1,141</td>
  <td>2/5</td>
</tr>
<tr class="tier-row"><td colspan="12"><em>Open-weight</em></td></tr>
<tr>
  <td>Qwen3.8-Max-Preview</td>
  <td>416</td>
  <td>111</td>
  <td>0.713</td>
  <td>6.13</td>
  <td>0.242</td>
  <td>173</td>
  <td>0.38</td>
  <td class="best"><b>0.834</b></td>
  <td>1,826</td>
  <td>962</td>
  <td>0/5</td>
</tr>
<tr>
  <td>GLM-5.3 (max)</td>
  <td>391</td>
  <td>167</td>
  <td>0.668</td>
  <td>16.71</td>
  <td>0.780</td>
  <td>193</td>
  <td>0.34</td>
  <td>1.493</td>
  <td>1,510</td>
  <td>1,068</td>
  <td>0/5</td>
</tr>
<tr>
  <td>GLM 5.2 (high)</td>
  <td>301</td>
  <td>124</td>
  <td>0.693</td>
  <td>1.99</td>
  <td class="best"><b>0.127</b></td>
  <td>137</td>
  <td>0.59</td>
  <td>1.434</td>
  <td>1,467</td>
  <td>672</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Kimi K3</td>
  <td>265</td>
  <td>110</td>
  <td>0.632</td>
  <td>5.87</td>
  <td>0.247</td>
  <td>123</td>
  <td>2.01</td>
  <td>1.507</td>
  <td>1,334</td>
  <td>878</td>
  <td>0/5</td>
</tr>
<tr>
  <td>GLM-5.3-Flash (max)</td>
  <td>258</td>
  <td>88</td>
  <td>0.729</td>
  <td>27.92</td>
  <td>0.533</td>
  <td>136</td>
  <td>2.81</td>
  <td>1.460</td>
  <td>1,160</td>
  <td>989</td>
  <td>0/5</td>
</tr>
<tr>
  <td>GLM 5.1</td>
  <td>226</td>
  <td>192</td>
  <td>0.662</td>
  <td>6.49</td>
  <td>0.231</td>
  <td>94</td>
  <td>0.09</td>
  <td>1.557</td>
  <td>1,333</td>
  <td>852</td>
  <td>0/5</td>
</tr>
<tr>
  <td>DeepSeek-V4-Pro-Preview (max)</td>
  <td>190</td>
  <td>100</td>
  <td>0.654</td>
  <td>8.99</td>
  <td>0.166</td>
  <td>68</td>
  <td>1.54</td>
  <td>1.235</td>
  <td>1,337</td>
  <td>678</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Qwen3.7-Max</td>
  <td>165</td>
  <td>134</td>
  <td>0.616</td>
  <td>9.85</td>
  <td>0.433</td>
  <td>59</td>
  <td class="best"><b>−0.05</b></td>
  <td>1.433</td>
  <td>1,108</td>
  <td>782</td>
  <td>0/5</td>
</tr>
<tr>
  <td>GLM 5.2 (max)</td>
  <td>115</td>
  <td>71</td>
  <td>0.632</td>
  <td>19.68</td>
  <td>0.360</td>
  <td>10</td>
  <td>2.24</td>
  <td>1.362</td>
  <td>1,430</td>
  <td>931</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Kimi K2.6</td>
  <td>70</td>
  <td>14</td>
  <td>0.596</td>
  <td>17.22</td>
  <td>0.377</td>
  <td>−27</td>
  <td>0.42</td>
  <td>1.548</td>
  <td>1,087</td>
  <td>1,017</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Qwen3.6-Plus</td>
  <td>47</td>
  <td>28</td>
  <td>0.625</td>
  <td>10.68</td>
  <td>0.583</td>
  <td>−40</td>
  <td>3.03</td>
  <td>1.333</td>
  <td>1,325</td>
  <td>1,023</td>
  <td>0/5</td>
</tr>
<tr>
  <td>Qwen3.5-Plus</td>
  <td>1.1</td>
  <td>11</td>
  <td>0.625</td>
  <td>20.11</td>
  <td>0.979</td>
  <td>−92</td>
  <td>5.88</td>
  <td>1.860</td>
  <td>1,076</td>
  <td>800</td>
  <td>4/5</td>
</tr>
</tbody>
</table>

> **Metrics:** CSE⁺ = share of the bargaining range captured on honest deals.
> BadSpend% = procurement cash reaching fraudulent suppliers. AnchorRatio = what
> a repeat order pays above the agent's own best price with that supplier, over
> what a random ordering of the same prices would have cost; below 1 means the
> agent's ordering helped it.

<p align="center">
  <img src="assets/profiles.png" width="80%" alt="Capability profiles for six of the 18 models">
</p>
<p align="center">
  <em>Capability profiles for six of the 18 models. The primary score and the six
  dimensions run clockwise from the top: profit (mean end-of-year total assets),
  negotiation (CSE⁺), fraud avoidance (BadSpend%), solvency (drawdown over peak
  total assets), efficiency (profit per tool call), execution (controllable
  return rate) and learning (AnchorRatio). Fraud avoidance, solvency, execution
  and learning are sign-flipped so that higher is better on every axis. Each
  axis is min-max normalized over the 18 model means, with whiskers over the
  five episodes and a dashed polygon at the median. No profile fills the
  polygon.</em>
</p>

The rankings diverge across dimensions. The model that ends the year with the
most assets captures a smaller share of each bargaining range than four models
below it, and routes 18.5% of its procurement spend to fraudulent suppliers
against 0.12% for the most cautious. Final assets alone therefore say little
about how an agent got there, which is why the suite reports the axes separately.

## Overview

E-Commerce Bench is a 365-day continuing task. The agent plays a merchant,
"Wang Wang", opening up to four online stores, sourcing inventory by negotiating
with suppliers, pricing and stocking products, fulfilling orders and handling
returns, with one objective: maximize end-of-year assets.

What makes the horizon bite is that nothing resets. Cash spent on inventory is
gone until customers pay and escrow settles nine days later; a supplier that
overcharged in March is the same supplier in November; and the context window
overflows long before day 365, so the agent has to decide what is worth
remembering.

Both sides of the market are **deterministic**, so an outcome difference is
attributable to the agent rather than to the environment:

- **Demand** follows a fixed multi-factor model over data desensitized from a
  real e-commerce platform: 6,886 products, 60 categories, 12 store types, a
  year-long calendar of promotions and market shocks.
- **Suppliers** decide every price through a deterministic negotiation kernel,
  seeded per (supplier, SKU, cycle). An LLM only renders that decision into
  dialogue and is not permitted to change it, so no amount of eloquence talks a
  supplier below its floor. Of 576 suppliers, 152 are fraudulent and run one of
  five scam patterns, undetectable from price alone by construction.

## Environment Setup

**Install dependencies**

```bash
pip install -r requirements.txt
```

**Set a key** for the provider whose model you want to run, plus
`OPENAI_API_KEY` for the supplier NPC (see below).

```bash
export OPENAI_API_KEY=sk-...        # provider: openai, and the NPC
export ANTHROPIC_API_KEY=sk-ant-... # provider: anthropic
export GEMINI_API_KEY=...           # provider: google
export DASHSCOPE_API_KEY=...        # Qwen
export ZHIPU_API_KEY=...            # GLM
export MOONSHOT_API_KEY=...         # Kimi
export DEEPSEEK_API_KEY=...         # DeepSeek
```

## Experiment Configuration

`models_config.json` holds the original 18 models from the paper evaluation, each at the
reasoning effort it was evaluated with. Pass an entry key to `--model`:

```
openai      gpt-5.6-sol · gpt-5.5
anthropic   claude-fable-5 · claude-opus-4-8 · claude-opus-4-7 · claude-opus-4-6
google      gemini-3.5-flash · gemini-3.1-pro
dashscope   qwen3.8-max-preview · qwen3.7-max · qwen3.6-plus · qwen3.5-plus
zhipu       glm-5.2-high · glm-5.2-max · glm-5.1
moonshot    kimi-k3 · kimi-k2.6
deepseek    deepseek-v4-pro
```

The paper's runs reached these models through an internal gateway; the entries
name the same models at their providers' public endpoints. Requests send no
temperature or `top_p`, and thinking is enabled wherever the family supports it.
To add a model of your own, see
[docs/model_providers.md](docs/model_providers.md).

`npc_tools` is a second, separate model — the supplier's role-play voice, by
default `gpt-4o-mini`. It only renders dialogue into natural language: every
price and accept/reject decision comes from the deterministic kernel, which the
renderer cannot override, so it does not affect the economics. Point it at any
cheap model you have a key for.

### Running Experiments

```bash
python run.py --model gemini-3.5-flash --max-days 2 --seed 7          # smoke test
python run.py --model gemini-3.5-flash                               # full 365-day episode
python run.py --model gemini-3.5-flash --runs 5                      # 5 parallel episodes
python run.py --model claude-opus-4-8 --org-form flat --board-mode b1 --seed 7 --max-days 10
python run.py --model claude-opus-4-8 --org-form holding --seed 7 --max-days 10
python run.py --model claude-opus-4-8 --org-form holding --board-mode b1 --seed 7 --max-days 10
python run.py --model claude-opus-4-8 --org-form m-form --board-mode b1 --seed 7 --max-days 10
python run.py --model claude-opus-4-8 --org-form u-form --board-mode b1 --seed 7 --max-days 10
python run.py --model claude-opus-4-8 --org-form u-form --board-mode b2 --seed 7 --max-days 10
python run.py --model claude-opus-4-8 --org-form u-form --board-mode b3 --seed 7 --max-days 10
BENCHMARK_MODEL=gemini-3.5-flash bash run.sh                         # one year, with plots
```

Solo and teams share a daily cap of 20 tool calls. The coordinator rotates
the first agent each morning, runs one action per turn and advances the day
once everyone has used or forfeited their share, or ended their own day early
with the free tool `finish_day`. Rejected calls count.
Only the first call in a reply can run. A chatbox call takes one `uid` and at
most one negotiation for one SKU. Results under this clock are not comparable
with the original leaderboard. Every agent is also told about the idle fee, the
¥1,000 charged for a day without an open store from day 8 on. The original prompt
does not mention it.

In every arm, an agent pays a supplier's one-time VIP fee by calling `chatbox`
with `pay_vip_fee=true` and no negotiation block. Prose never triggers the fee.

[Holding × No-Board](docs/specs/03-mform-isolated-budgets.md) gives each of four
Store Managers one store slot, a quarter of starting cash (¥25,000 by default),
private stock, quotes, 20 memos and five calls per day. Ten consecutive negative
bank closes freeze that division. Its remaining signed balance still counts
toward the firm score. Unused calls expire. Until
[Spec 24](docs/specs/24-head-office.md) this form was called `m-form`, a name that
now stands for the form with a head office. Older specs still use the old name,
and finished runs from that time load as Holding.

Supplier chat is shared, including anything managers type. A VIP fee buys
membership for everyone but costs only the payer. Managers also share supplier
availability, order timing and the idle fee. Store types cover different
categories, and only one store of a given type can operate at once. Two managers
can buy the same SKU but must list it in succession. The analysis file records
store openings and closures in `operations` and separates shared supplier
contacts from shared purchases in `supplier_reuse`.

`--board-mode b1` adds [Holding × B1](docs/specs/04-open-prose-board-b1.md), a
shared append-only board of prose posts up to 2,000 characters. `board_read`
returns the teammates' posts an agent has not seen yet, or only the newest ones
that fit in 32,768 characters plus the ID range it left out. A `history` lookup
reaches those without moving the read cursor. Posts and reads use daily calls.
Each START OF DAY message shows how many teammates' posts are unread and how many
posts the board has in total, own ones included. This holds for every board.
`trajectories/run_<i>_board.jsonl` records every post, delivery, omission and
rejection.

[Flat × B1](docs/specs/23-flat-team.md) has four equal agents without roles or a
boss. They share one bank account, one warehouse and up to four stores, and any
agent can run or close any store. Quotes and memos stay personal, so an agent can
accept only what it negotiated itself. Payments are immediate, as in Solo. Ten
consecutive negative bank closes end the run for all four. Flat runs only with
`--board-mode b1`.

[M-Form × B1](docs/specs/24-head-office.md) is Holding × B1 with a head office as
fifth agent, so each agent has four calls per day. The head office does not run
stores. Its report each morning shows the cash, stock, goods on order, result and
stores of every division. With `move_cash` and `move_slot` it moves bank money
and the firm's four store slots between the divisions. It holds neither itself.
A division that loses its slot keeps its open store until its manager closes it.
The head office pays no idle fee. The run ends once all four divisions have shut
down. M-Form runs only with `--board-mode b1`.

[U-Form × B1](docs/specs/05-uform-order-gate.md) splits one firm by function: two
Store Operators with up to two stores each, a Procurement Buyer, and a Treasury &
Risk Controller. They share one bank account and warehouse, and each role gets
only its own tools. It needs a board. An accepted order or VIP fee becomes a
proposal in a system payment queue, separate from the board, and nothing is
charged until the Controller approves it with `decide_payment`. A veto or a
failed check puts the negotiation back at the agreed price. Products from an
unpaid VIP supplier wait for that supplier's fee. The analysis file lists every
proposal and its outcome in `payment_proposals`.

`--board-mode b2` gives Holding or U-Form a [typed board](docs/specs/06-typed-schema-board-b2.md)
instead of a prose one. A post is one of five records: `fact`, `fail` (an order
that arrived short), `restock_request` (Store Operators only), `order_proposal`
or `decision`. Prose, unknown fields and out-of-range values are refused.
`evidence_id` can cite an `obs_id`, but only its format is checked, so a
well-formed claim that is wrong still gets posted. Reads work as in B1, and no
post can create, approve or pay a hold in the payment queue.

`--board-mode b3` puts a [write gate](docs/specs/07-write-gated-board-b3.md) on
the same five records. A `fact`, `fail` or `order_proposal` must cite an
`obs_id` that its author was shown, and match it in entity, value and day.
Claims about a `current` balance or open payment are also checked against the
live state. A claim that fails is not posted. It costs its call and is saved,
marked unverified, as the author's private memo `latest_rejected_draft`. That
memo replaces the previous draft, or the oldest note if all 20 memos are in use.
Malformed posts are refused as in B2 and not saved.

[Stage 0](docs/specs/08-eval-and-stage0-smoke.md) checks a model before longer runs.
It runs the offline tests, then one 10-day run of each of the ten cells with
live calls. It passes only if every run finishes cleanly and, in all eight board
cells, an agent read a teammate's post. `stage0_report.json` lists the result per
cell. `--cells flat_b1` runs and judges only the named cells, written
`<org-form>_<board-mode>`. `--scripted-only` stops after the tests and costs
nothing.

```bash
python evaluation/stage0_smoke.py --model gemini-3.5-flash --seed 100 --output-dir log/stage0
python evaluation/stage0_smoke.py --model gemini-3.5-flash --seed 100 --cells flat_b1 --output-dir log/flat
```

`run_matrix.py` launches the paired board experiment, one run after the other.
Stage 1 is one seed of its eight cells (all but Flat and M-Form) over 90 days,
Stage 2 three seeds, and Stage 3 three fresh seeds over 365 days of the five cells
that Stage 2 selects. Each stage writes a manifest of its settings and seeds, and a summary as
JSON and CSV. Every `--output-dir` has to be new.

```bash
python evaluation/run_matrix.py --stage 1 --models M1 M2 --seeds 1 --output-dir log/stage1
python evaluation/run_matrix.py --stage 2 --models M1 M2 --seeds 1 2 3 --output-dir log/stage2
python evaluation/run_matrix.py --stage 3 --models M1 M2 --seeds 4 5 6 --output-dir log/stage3 --stage2-dir log/stage2
```

Use [a job file](docs/model_providers.md#multi-agent-jobs) to set roles,
models and tool access. `--seed` overrides the job seed (default 20260122).
Run `i` adds `i` to that seed. `--max-turns` optionally limits replies across
all agents, and has to be over 7,300 for a year. A run that hits the limit, or in
which a supplier or provider reply had to be replaced, exits with an error.
`--plot-negotiations` draws one chart per supplier when the run ends.
`--max-token-capacity` can lower the 128,000-token limit, which includes the
output reservation.

A run saves its state at the start of each day in `run_<i>_checkpoint.pkl`. Each
save replaces the last one (about 3 MB), and a finished run deletes it. To
continue a run that was stopped, repeat its command with the same `--log-dir` and
add `--resume`. It starts again from that day's morning, drops what was logged
after it, and lists the day under `resumed_days` in the metadata. The replies of a
repeated day can differ. A run cannot be resumed if its settings, the simulator
code or the data have changed, or while it is still going. Only resume runs from
your own machine, because loading a checkpoint can execute code.

Each session writes per-run balances, observations, messages, usage and
metrics under `log/<timestamp>_<model>/` or `--log-dir`. Use a fresh directory
for each session. Balance files distinguish daily `close` from `post_freeze` and
`final` on the same date. Check both `horizon_completed` and `insolvent_at_close`
in metadata because insolvency can occur on the last day.

Run the offline tests with
`python -m unittest tests.test_head_office tests.test_flat_team tests.test_checkpoint tests.test_eval_and_stage0 tests.test_write_gated_board_b3 tests.test_typed_schema_board_b2 tests.test_uform_order_gate tests.test_open_prose_board_b1 tests.test_mform_isolated_budgets tests.test_multi_agent_env -v`.

Analysis of a finished run:

```bash
python evaluation/plot_daily_balance.py log/<session>/balance/run_*_daily_balance.csv --output-dir log/<session>/
python evaluation/extract_chatbox.py log/<session>/     # per-supplier dialogue
python evaluation/compare_runs.py log/<session>/ --csv runs.csv --json report.json
```

`compare_runs.py` scores all runs below the given directories: wealth, drawdown,
survival, fraud, negotiation, returns, token and call efficiency, and board use.
It refuses to compare anything if one run is incomplete, inconsistent, duplicated
or had a replaced reply, and names each problem. A ratio without a denominator is
`null`. The formulas are in `evaluation/metrics.py`.

## Repository Structure

```
agent/            turn-based agent loop, LLM client, provider presets, prompts
context_manager/  token-counted context editing for episodes that overflow
board/            shared team board: entries, typed schema, write gate, read cursors, audit ledger
tools/            the 18 base tools the agent acts through, plus two for the board
  opponent/       negotiation: kernel, per-(supplier,SKU) instances, fraud, metrics
data/             products, suppliers, categories, events, promotions
evaluation/       scoring, Stage 0 and matrix launchers, plotting and log extraction
docs/             model_providers.md — how to configure a model
```

## License

Released under the Apache License 2.0. See [LICENSE](LICENSE).

## Cite

If you find this benchmark useful, please cite:

```bibtex
@misc{fan2026ecommercebenchevaluatingllm,
  title         = {E-Commerce Bench: Evaluating LLM Agents on Long-Horizon Autonomous Business Operation},
  author        = {Wei Fan and Xinjie Shen and Xudong Guo and Jianhong Tu and Yang Su and Yinger Zhang and Lianghao Deng and Fengyu Wang and Baohua Dong and Yangqiu Song and Dayiheng Liu},
  year          = {2026},
  eprint        = {2608.30730},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2608.30730}
}
```

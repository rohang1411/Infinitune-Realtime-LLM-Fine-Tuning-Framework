# 02. Design specification

The mock-up (`mockup/mockup.html`) is the visual reference. Where it and this file differ, this file wins. Known differences are listed in section 11.

## 1. Principles

1. **Answer first.** Each screen opens with a sentence a non-expert understands. Evidence follows.
2. **One question, one chart.** If a chart needs a paragraph to be read, change the chart.
3. **Space and hairlines, not boxes.** No cards, shadows, coloured side stripes, gradients or decorative icons.
4. **Quick and Advanced show the same truth.** Advanced adds detail. It never contradicts Quick, and Quick never hides a bad result.
5. **Same thing, same look.** Fine-tuned is always blue, prompted is always grey, a simple method is always orange.

## 2. Places and addresses

Hash routes, so that the offline file works from disk.

| Address | Screen |
|---|---|
| `#/overview` | All tests in one list, grouped by question |
| `#/tests/<id>` | One test. Ids: `imdb`, `e2e`, `gsm8k`, `alpaca`, `gate`, `stream`, `delivery`, `speed` |
| `#/tests/all` | Every test's summary on one page |
| `#/next` | Future tests, and what we do not claim |
| `#/data` | Runs, tables, files, upload and folder loading |

State in the query part of the hash: `mode=advanced`, `c=default,lora_r=64` (selected configurations, comma separated and URL-encoded), `base=default`,
`row=595`, `group=fixed`, `run=seed43`. Defaults are left out of the address. An unknown value falls back to the default without an error.
The first visit opens Quick. The last mode used is remembered in `localStorage` inside a `try`, and the address always wins.

New dataset tests appear by themselves: a ledger row with an unknown `task` creates a test entry with generic labels (see `03`, section 2).

## 3. Header

Left: "InfiniTune results". Then Overview, Tests, Next tests, Data. Right: the Quick / Advanced switch, then the theme button.
60 px tall and sticky on desktop. On a phone: title, switch and theme button on the first line, places on the second, 100 px at most, and only the second line sticks.
Pressing the switch keeps the place and the scroll position of the section being read.

## 4. Screens

### Overview (Quick)

- H1, one paragraph of at most 45 words, then three groups: "Does training make the model better?", "Can it keep learning safely?", "Does the system hold up?"
- Each test is one row, and the whole row is a link. Left: name, dataset, verdict. Middle: metric caption, two or three bars with values, one or two sentences. Right: arrow.
- After the groups: "What is still missing", two sentences and a link to Next tests.
- A quiet line at the bottom: date of the newest result, number of result files, link to Data.

### Overview (Advanced)

The same list. Each row gains a compact line under the bars: difference from the main baseline with its interval for each seed, number of test items, hardware. Nothing else.

### One test (Quick)

In this order, and nothing more: test tabs, H1, summary (at most 45 words), verdict, large bars, "What this means" (three points at most, each a bold finding plus one sentence), "One example", and a link to Advanced.
Tests with no written answers (gate, stream, delivery, speed) skip the example.

### One test (Advanced)

Quick content first, minus the single example. Then the sections for that test, from section 5. Last, always: "How this was measured", with model, settings, test items, hardware, time, memory, source files, and what the test cannot show.
A small list of the sections is shown at the top right on screens of 1,200 px and wider, so that a reader can jump. It is not sticky on smaller screens.

### All on one page

The Quick heading, summary, verdict and bars for each test, separated by space and a hairline. In Advanced mode each block also has its Advanced sections, **closed**, with a button per section. Sections draw their contents only when opened.

### Next tests, Data

See phase 8. Next tests is a ruled list like the Overview. Data has three tabs: Runs, Tables, Files.

## 5. Advanced sections per test

| Test | Sections, in order |
|---|---|
| `imdb` | Configurations. Which mistakes it makes (2×2 table per run). By review length. Against a simple method (paired difference). Read the answers |
| `e2e` | Configurations. Which facts go missing (missing, wrong or added, per attribute). By number of facts. Other text metrics (small table). Read the answers |
| `gsm8k` | What training fixed and broke. Configurations. How answers fail (no final number, arithmetic slip, wrong method). By number of steps in the solution. Read the answers |
| `alpaca` | Loss by run. Configurations. What this does not show. Read the answers, once the judge test has saved some |
| `gate` | Every decision (one dot per update: change in accuracy with interval, against the allowed margin). How the margin changes the outcome. Repeats per damage level |
| `stream` | Accuracy over time. Did it forget? (accuracy on the old test set). What each policy accepted and refused. What we predicted, and what happened. How much the data drifted |
| `delivery` | Each check in plain words. Timeline of versions. Response time (distribution, with the swap marked) |
| `speed` | Training speed (every timed round as a dot). Memory. What made the stream run faster. Does the memory estimate hold? |

Not on the test pages: metric cross-check, truncation study and dataset census. They go to Data, tab Tables, under "Checks on the evaluation itself", with one line linking there from "How this was measured".

## 6. Tokens

Define once in `results.css`. No other colours or sizes in the files.

| Token | Light | Dark | Use |
|---|---|---|---|
| `--page` | `#fcfcfa` | `#141413` | Background |
| `--soft` | `#f4f4f1` | `#1f1f1d` | Switch, selected tab, hover |
| `--ink` / `--ink2` / `--ink3` | `#171716` / `#55554f` / `#6d6d66` | `#efefec` / `#b8b8b1` / `#9c9c95` | Headings and values / body / captions |
| `--line` / `--grid` / `--axis` | `#e4e4de` / `#ecece7` / `#bdbdb5` | `#30302d` / `#272725` / `#52524d` | Hairlines / chart grid / axis |
| `--tuned` | `#257de0` | `#338ced` | Fine-tuned, our system, default configuration |
| `--prompt` | `#8c8c8c` | `#8a8a8a` | Prompted base, reference system, no check |
| `--simple` | `#f47230` | `#e76624` | Simple non-LLM method; second configuration; strict check |
| `--c3` / `--c4` | `#00b894` / `#6a4ce2` | `#00a888` / `#9887ef` | Third and fourth configuration |
| `--good` / `--warn` / `--bad` | `#0f7b3c` / `#8a5a00` / `#b42318` | `#4cc479` / `#e3b341` / `#ff7b72` | Verdict text only |
| `--shade` | `rgba(236,70,71,.09)` | `rgba(235,98,99,.12)` | Damaged-data windows |

Checked on 2026-12-23: every text colour has at least 5.07:1 contrast on its background. The four chart colours pass the colour-blindness check in both themes.
Orange and green are under 3:1 on the light background, so **a mark in those colours always has a printed label or value beside it**.

Type: Inter variable (latin, one 48 KB `woff2`, OFL licence; add the licence text as `inter-LICENSE.txt`), fallback `system-ui`. Exactly five sizes: 40 (30 on phones), 24, 18, 16, 14 px. Chart text is 13 px on screen and never smaller.
Weights 400, 550 and 600. Numbers in tables use `font-variant-numeric: tabular-nums`. Text columns are at most 68 characters wide.

Space: multiples of 4. 64 px between sections (48 on phones), 28 px inside rows. Content width 1,080 px plus 24 px side padding. Corner radius 8 px for controls, 4 px for bar ends.

## 7. Charts

One small library, `results-charts.js`. Each function takes data and a width in pixels and returns an SVG node. **Charts redraw at the width of their container** (use `ResizeObserver`); scaling a wide SVG down on a phone makes text unreadable.

| Chart | Used for | Rules |
|---|---|---|
| Bars (HTML, no SVG) | Quick summaries | Start at zero. Value printed at the end. At most four bars. Same scale within a test |
| Interval dots | Configurations, seed results, gate decisions | One dot per run, 95% line, shared axis printed under the table, vertical line at the baseline |
| Lines | Accuracy over time, training loss | At most four lines. Names at line ends when they fit, else a legend above. Axis for accuracy starts at 0 |
| Small multiples | Stream runs | Same axes in every panel |
| 2×2 table | IMDb mistakes | Counts first, tint second |
| Dot strip | Response time, timed rounds | Show each value; mark the median |

Never: two different y axes, pie or gauge charts, 3D, radar, stacked areas, a chart with one value, truncated bar axes, gradient fills.

Every chart has: a heading that states the finding or the question, the unit, "lower is better" when that is so, a tooltip that also works with keyboard focus and tap, a "Show as table" button in Advanced, an `aria-label` that states the finding.

Colour in comparisons: the default configuration is always `--tuned`. Others take the next free colour when picked and **keep it** until removed. Ordered settings compared alone (rank 4, 16, 64) use light to dark steps of blue.

Training loss: draw a running average (window of 5 logged points) at full strength and the raw line at 25% opacity. Start the y axis at zero and leave out the first point when it is over three times the second; say so in the caption.

## 8. Wording

- Plain words on the first level. The technical name comes second and small: "Movie review sentiment", then "IMDb".
- Use: test, run (one training with one seed), configuration, test item, prompted, fine-tuned, check (gate), damaged data.
- Do not use on Quick screens: gate, arm, incumbent, candidate, adapter, seed, CI, p-value, McNemar, ROUGE without explanation, tokens.
- Numbers: accuracy as `91.8%`; accuracy differences as `+2.1 points`; ROUGE-L and loss to three and two decimals; intervals as `0.5 to 1.5`, never `±` in Quick. Use the real minus sign. If an end of an interval rounds to zero, print one more decimal, so that "−2.0 to −0.02" does not read as touching zero.
- Always say how many: "3 runs", "300 questions", "4 of 5".
- Say what a result does not show, once, where it matters.
- No exclamation marks, no "impressive", "robust", "state of the art".

Policy names on screen:

| Code | Quick | Advanced |
|---|---|---|
| `A_no_gate` | No check | No check: every update is used |
| `D_fresh_only` | Simple check | Simple check: tested on recent data |
| `C_two_set` | Strict check | Strict check: tested on recent and old data |
| `B_anchor_only` | not shown | Old data only |
| `F…`, `G…` | not shown | Use the text in `arm_label`, reviewed in phase 7 |

### Verdict labels

| Key | Icon | Colour | Text |
|---|---|---|---|
| `clear_gain` | ▲ | good | Clear gain |
| `matched_by_simple` | ◆ | warn | Works, but a simpler method matches it |
| `no_clear_change` | ● | ink2 | No clear change |
| `proxy_only` | ● | ink2 | Not proven yet |
| `clear_loss` | ▼ | bad | Worse than the baseline |
| `checks_passed` | ▲ | good | All checks passed |
| `design_not_supported` | ▼ | bad | The planned design did not win |
| `about_equal` | ● | ink2 | About the same |
| `not_measured` | ○ | ink3 | Not measured yet |

Add ", one run" whenever the result rests on a single run. Rules for choosing a label are in `03`, section 3.

## 9. Motion and speed

Motion: bars grow once when a test opens (500 ms). When a configuration is added or removed, dots and bars move to their new place (250 ms). Changing place cross-fades with the View Transitions API where the browser has it (about 93% do), and simply switches elsewhere.
Nothing loops, bounces or counts up. With `prefers-reduced-motion: reduce` there is no motion at all. Live refresh never replays an animation and never moves what the reader is looking at.

| Budget | Limit |
|---|---|
| First useful paint on `ui --results reports`, bundle already built | 1 s on Rohan's laptop |
| Response to a click | 100 ms |
| Page scripts and styles, uncompressed, without the font | 200 KB |
| `/api/results` on the repository data | 3 MB (it is 2.9 MB today; move raw tables behind `/api/results/table`) |
| Offline file | 5 MB |
| Row scores for one test | 250 KB |

## 10. Accessibility and other states

- Everything works with the keyboard: tabs are links, chips are buttons with `aria-pressed`, dialogs trap focus and close with Escape. Focus is always visible.
- One `h1`, headings in order, a "Skip to content" link, focus moves to the `h1` after a change of place.
- Text zoom to 200% and a width of 320 px without sideways scrolling, except tables, which scroll inside their own box with a visible edge.
- Tap targets are at least 40 px tall on touch screens.
- Loading: grey lines in the shape of the content after 300 ms, never a spinner over the page. Error: what failed, which file, what to do. Empty: "No results yet" and the command that makes some. Partial: show what exists and name what is missing.
- Forced colours and print: bars get a border; print shows the light theme, opens all sections of the current test and hides the header.

## 11. Where the mock-up falls short of this spec

The builder must follow the spec here, not the mock-up:

1. SVG charts shrink on phones instead of redrawing.
2. No tooltips, no "Show as table", no shared axis under the interval dots.
3. Gate, delivery and speed have only a summary, and their numbers and sentences are typed into `page.js`. In the product they come from the bundle.
4. Colour follows position in the selection, not the configuration.
5. The comparison is not kept in the address.
6. The word "seed" and H1 to H6 in their registered wording appear without a plain version beside them.
7. It uses 8 or 9 font sizes. The product uses five, plus 13 px inside charts.
8. No Data page.
9. Raw training loss without smoothing.
10. Its addresses use `#/tasks/…` and `#/roadmap`. The product uses the addresses in section 2.

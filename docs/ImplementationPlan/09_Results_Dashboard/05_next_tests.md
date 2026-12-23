# 05. Next tests

Source for the "Next tests" page (phase 8). Times marked * are guesses, not measurements. Nothing here has been run.

## 1. Ready to run (built, waiting for a GPU or a machine)

Commands and send-back files: [`08_Runbook_Pending_Runs.md`](../08_Runbook_Pending_Runs.md). Rules written in advance: [`07_Credibility_Tests.md`](../07_Credibility_Tests.md), [`PREREG-clean-stream.md`](../PREREG-clean-stream.md).
The order here is by how much the result could change what we say. The runbook's order is by convenience; either works, since rows are independent.

| # | Question | Campaign | Needs | If it goes well, we can say | If it does not |
|---|---|---|---|---|---|
| N1 | Does continual updating beat training once, on undamaged data? | `gate-stream-clean` | L4, up to 3.5 h* | Continual beat frozen by X points in 3 of 3 runs | The project's main idea is not supported on this data. Say so first on the Overview |
| N2 | Is our maths scoring right? | `cred-gsm8k` | T4, 30 min* | Our scorer agrees with the standard one | Fix the scorer and mark every GSM8K number as withdrawn until rerun |
| N3 | Can we match the LoRA paper on E2E? | `cred-e2e-repro` | L4, 2 to 3 h* | Training and scoring reproduce a published number | Our E2E gain stays an internal comparison only |
| N4 | Where does the safety check start to fail? | `cred-gate-curve` | T4, 2.7 h* | An acceptance curve on unseen rows and two datasets | Narrow the claim to damage of 25% and more |
| N5 | How long does an approved update take to reach users? | `gate-stream-clean-kafka` | L4, 1 h*, with N1 | p50 and p95 over 20 or more swaps | Delivery stays "one swap seen" |
| N6 | Are the instruction answers better? | `cred-alpaca-judge` | T4, 40 min* | A judge preferred the tuned answers in X% | Alpaca stays "Not proven", or becomes "No clear change" |
| N7 | How fast can it serve, and what does a swap cost? | `loadtest` | T4, 1 h* | Requests per second within a delay limit; slow-down during swaps | Serving claims stay off the page |
| N8 | Does it work with larger models? | `scale` | L4, 1.7 h* | Trains and scores at 1.5B and 3B | Record memory and failure |
| N9 | Does the memory estimate hold on machines we did not tune it on? | `cred-fit-accuracy`, Mac and Windows scripts | T4, Mac, laptop | Median error within 15% | Show the estimate with its real error |

## 2. Worth building next

| # | Question | Design | Cost | Decision rule, written now |
|---|---|---|---|---|
| B1 | Can every configuration be compared with its own default? | Rerun the four default presets, seed 42, with saved answers. Existing code | T4, about 30 min* | None. It completes the data. The scores should match the old seed-42 runs within 1 point; if not, investigate first |
| B2 | Are the facts right in the restaurant sentences? | Slot error rate on saved answers (`03`, section 7) | CPU, minutes | Better if the paired interval of tuned minus prompted errors lies below 0 in every seed |
| B3 | Is any test item also in the training data? | Exact and near-duplicate search (as in the stream preparation, threshold 0.8) between train and test for the four datasets | CPU, minutes | Report the share. If over 1%, report scores without those items too |
| B4 | Is the GSM8K change real? | All 1,319 test questions in place of 300, seeds 42 to 44, after N2 | T4, about four times the present scoring time | Smallest noticeable change falls from about 7.7 to about 3.7 points. A gain is claimed only if all three intervals exclude 0 |
| B5 | Is prompting being treated fairly? | Prompted base with 5 random example sets per task, and an instruction-tuned model of similar size prompted with no examples | T4, 1 h* | Compare against the best average, not the worst draw. E2E's prompted score moves .075 between draws today |
| B6 | Do the better settings hold up? | Two more seeds for IMDb learning rate 1e-3 and rank 64, E2E rank 4 and 64 | T4, 1.2 h* | Call a setting better only if the adjusted interval excludes 0 with three seeds |

## 3. Ideas, in order of value

| # | Question | Why it matters | Sketch |
|---|---|---|---|
| I1 | Does learning new data make it forget old skills? | Central to any continual system; labs always ask | Score each tuned model on the other three tasks and on a small general text set, before and after |
| I2 | Is continual updating better than retraining from scratch? | N1's yearly policy pushes the continual adapter. It is not a retrain | Full retrain at each year, same total steps, same test months |
| I3 | How little training is enough? | Turns "it works" into advice | Accuracy against steps at 50, 100, 300, 1000 with 3 seeds |
| I4 | Does the model know when it is unsure? | Needed for any real use of a classifier | Calibration error and accuracy at each confidence level on IMDb |
| I5 | Does it hold on different text? | IMDb accuracy may not carry over | Score the IMDb model on other review sites without training |
| I6 | Does the safety check catch other kinds of damage? | Only wrong labels have been tried | Duplicate floods, off-topic text, a hidden trigger phrase, slow drift |
| I7 | What does an update cost? | Makes the result useful to a team | GPU minutes, energy and price per point gained, from saved run data |
| I8 | What happens when parts fail? | Production question | Kill the server, broker and trainer during a run; count lost and wrong answers |

I6's old-knowledge variant (test 8) was checked and is **not possible on this data** under its written rule. A corrected rule needs a new registration first.

## 4. Rules for adding a test

1. Write the question, the measure, the sample size and the rule before running. Put them in a `PREREG-*.md` file if the result will be a headline.
2. Work out the smallest change that the test can notice. If that is bigger than the change you expect, get more items or do not run it.
3. Use at least three seeds for a headline. Compare with a prompted model and with one simple method.
4. Save every answer, not only the score.
5. Report the result whichever way it goes.

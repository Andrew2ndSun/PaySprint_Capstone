# PaySprint presentation script

Quang Tran

Individual AAI 590 capstone presentation

Target duration is about 5–6 minutes at a clear speaking pace. The eleven slides contain four scientific visualizations. The text below also appears in the PowerPoint speaker notes.

## Slide 1 — PaySprint

Allow about 25 seconds.

Hello, my name is Quang Tran. PaySprint is my individual capstone project. I studied whether machine learning could estimate stock trade outcomes more reliably than past outcome frequencies. I built a reproducible experiment and a research demo in Python with scikit-learn. The main finding was that the neural network's apparent improvement remained uncertain.

## Slide 2 — One setup, three possible outcomes

Allow about 30 seconds.

Each possible trade has three outcomes. A target means the price reaches five percent above entry first. A stop means the price reaches a lower barrier based on recent price range first. Timeout means neither barrier is reached within twenty-one sessions. Inputs use completed prices, and the simulated entry is the following session's open. My hypothesis was that price and risk features would improve these probability forecasts.

## Slide 3 — Timeout is the smallest class

Allow about 30 seconds.

I used adjusted daily prices from Yahoo Finance for ten U.S. stocks and the SPY benchmark. The study period was 2015 through 2025, with earlier history for calculating features. The training data contained 830 setups. Stop-first outcomes were most common, followed by target-first outcomes. Timeout represented about fifteen percent. This smaller class became an important challenge during evaluation.

## Slide 4 — Earlier dates train the models

Allow about 35 seconds.

I used calendar dates to split the data. Training covered 2015 through 2021. Validation covered 2022 and 2023. Testing covered 2024 and 2025. All stocks from the same decision date stayed together. I removed outcome windows that crossed split boundaries and fitted scaling on training data. The code selected model settings using validation Brier score. Earlier exploration of overlapping years limits how independent this evaluation is.

## Slide 5 — Three learned models share four inputs

Allow about 35 seconds.

The three learned models used the same features. These described relative momentum, price trend, volatility, and a modified average true range percentage. I compared logistic regression, random forest, and a small neural network with training outcome frequencies. The network had hidden layers of thirty-two and sixteen neurons. I searched regularization strengths and forest depth. The retained network used Adam, batches of sixty-four, and an L2 penalty of one.

## Slide 6 — Training loss fell and then leveled off

Allow about 35 seconds.

The network trained for 185 epochs. Its penalized training objective fell from about 1.42 to 0.98 and then changed more slowly. This shows that optimization learned patterns in the training data. The curve alone cannot tell whether those patterns generalize. I therefore evaluated probabilities on later dates and compared them with the frequency baseline. Validation loss was not recorded at every epoch, which limits diagnosis of overfitting.

## Slide 7 — Logistic regression had the lowest test error

Allow about 30 seconds.

The Brier score measures probability error, so lower values are better. Logistic regression had the lowest test score, about 0.5703. The neural network followed at 0.5729. The frequency baseline scored 0.5868, and the forest scored 0.5886. However, the frequency baseline had the lowest validation score. It therefore remained the default model under the selection procedure.

## Slide 8 — The MLP improvement is uncertain

Allow about 30 seconds.

The neural network reduced test Brier score by about 0.014 compared with the frequency baseline. I assessed uncertainty using five thousand bootstrap samples of consecutive date blocks. The ninety-five percent interval extended from minus 0.0455 to positive 0.0121. Because it included zero, the evidence did not clearly establish a reliable improvement. This leaves the hypothesis unresolved in the current sample.

## Slide 9 — The demo shows three probabilities

Allow about 30 seconds.

The command-line demo returns the stock, actual data date, model name, and three probabilities. This example manually selects the neural network for Apple at the end of 2025. The slide shows its four input features. It assigns about twenty-eight percent to target first, fifty-four percent to stop first, and eighteen percent to timeout. It is a historical inference example. The default frequency model produces the same training proportions for every case.

## Slide 10 — Limits of the current research demo

Allow about 30 seconds.

Several limitations affect interpretation and usability. The dataset includes ten surviving companies and only twenty-three test dates. Daily prices can leave the order of barrier crossings unclear. The demo also produces technical errors for invalid inputs and can return older data without an explicit warning. Production development would need clearer validation, data freshness monitoring, and forecasts saved before their outcomes occur.

## Slide 11 — Conclusion and next steps

Allow about 30 seconds.

The project produced a reproducible pipeline and showed why simple baselines matter. The small neural network had a better test Brier score than the baseline, but its uncertainty interval included zero. Unexpectedly, all four models failed to rank timeout first in the test set. My next steps would expand the historical stock universe, examine the rare class, and evaluate prospectively saved paper forecasts. Thank you.

## Recording checklist

- Rehearse with the slides and adjust your pace to stay within 3–7 minutes.
- Record your own voice while the slides are visible.
- Check that chart labels and the demo values are readable in the recording.
- Confirm that the uploaded video plays and that the instructor can access it.

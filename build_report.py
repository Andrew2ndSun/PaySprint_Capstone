"""Build the final capstone report from reviewed text and saved experiment results.

Run analyze_results.py first. The narrative describes the November 30, 2026
experiment; review the interpretation when changing data or model design.
"""
import argparse
import json
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent

CONTENT = {'intro': ['PaySprint is a stock research project that I extended for my individual capstone. I studied '
           'whether a model can estimate which event occurs first in a simulated stock trade. The price can '
           'reach a profit target, reach a stop, or reach neither level within 21 trading sessions. My '
           'primary hypothesis was that a neural network would estimate these outcome probabilities more '
           'accurately than a forecast based on training-period frequencies.',
           'The intended users are individual investors, students, and beginning financial analysts who want '
           'to examine the evidence behind a trading setup. Historical patterns can appear stronger after '
           'repeated strategy testing (Bailey & López de Prado, 2014). For this reason, the project '
           'evaluates probability error and uncertainty on later observations.',
           'The original PaySprint prototype downloads market data, calculates risk measures, creates '
           'research watchlists, and saves paper forecasts. For this capstone, I added a separate supervised '
           'learning pipeline with a frequency baseline, logistic regression, a random forest, and a small '
           'feedforward neural network. The completed demo returns three probabilities for a selected stock '
           'and date using saved data.',
           'I used adjusted daily market records from Yahoo Finance through yfinance (Aroussi, n.d.). The '
           'study covers ten U.S. stocks and the SPY benchmark from 2015 through 2025. I calculated '
           'predictors from completed price records and checked data quality before constructing the outcome '
           'labels. A future live system would collect new completed daily records and save forecasts before '
           'their outcomes become known.',
           'The experiment uses chronological training, validation, and test periods. I selected model '
           'settings with validation Brier score (Brier, 1950) and examined the neural network’s test-score '
           'difference from the baseline with a confidence interval. A useful outcome of this work is a '
           'reproducible comparison that makes both model performance and its limitations visible.'],
 'abstract': 'I developed PaySprint to estimate whether a simulated stock trade reaches a profit target, '
             'reaches a stop, or reaches neither level within 21 trading sessions. Daily market data '
             'supplied four price and risk predictors. I compared logistic regression, a random forest, and '
             'a neural network with historical outcome frequencies using 830 training, 230 validation, and '
             '230 test observations. The neural network’s test Brier score was 0.5729, compared with 0.5868 '
             'for the baseline. The 95% interval for the difference included zero. Logistic regression had '
             'the lowest test Brier score, while the baseline was selected by validation performance. These '
             'results leave the hypothesis of a reliable neural-network improvement unconfirmed and identify '
             'calibration and minority-class prediction as areas for further work.',
 'results': [['body',
              'I evaluated the four retained models on 230 simulated trades from 23 decision dates in '
              '2024–2025. The test set contained 109 stop-first outcomes, 99 target-first outcomes, and 22 '
              'time-limit outcomes. Table 1 summarizes the probability and classification results. Lower '
              'Brier scores indicate better probability forecasts, while higher macro F1 scores indicate '
              'better average classification performance across the three outcomes.'],
             ['table', 'Table 1. Validation and test performance'],
             ['body',
              'The historical-frequency baseline had the lowest validation Brier score and remained the '
              'default model. On the later test set, logistic regression had the lowest Brier score, '
              'followed by the MLP. This test ranking describes the later evaluation and was not used to '
              'change the saved model selection. Test accuracy was 47.4% for the baseline, 53.0% for '
              'logistic regression, 49.6% for the random forest, and 51.3% for the MLP.'],
             ['heading', '5.1 Training and optimization results'],
             ['body',
              'The retained MLP completed 185 training epochs. Its training objective decreased from 1.4209 '
              'to 0.9812, with a rapid early decline followed by smaller changes near the end (Figure 1). '
              'This objective includes the L2 penalty. The final MLP Brier scores were 0.5777 on training '
              'data, 0.5656 on validation data, and 0.5729 on test data. These values show no large training '
              'advantage. Changes in outcome frequencies across periods also affect this comparison. A '
              'validation-loss curve for each epoch was not saved, which limits the diagnosis of overfitting '
              'or underfitting.'],
             ['figure', 'mlp_training_report.png'],
             ['caption', 'Figure 1. MLP training objective across 185 epochs, including the L2 penalty.'],
             ['body',
              'Stronger MLP regularization improved validation performance within the tested settings. '
              'Penalty values of 0.01, 0.1, and 1 produced validation Brier scores of 0.6430, 0.6233, and '
              '0.5656. The shallowest forest also had the lowest validation Brier score among the forest '
              'settings. Its final training Brier score was 0.5516, compared with 0.5886 on the test set. '
              'This larger gap suggests weaker generalization, although changes in market conditions may '
              'also contribute. The trial with an MLP penalty of 0.01 reached the 500-epoch limit without '
              'convergence. The retained MLP completed training without this warning.'],
             ['heading', '5.2 Evidence for the hypothesis'],
             ['body',
              'The MLP’s test Brier score was 0.0140 lower than the baseline, equivalent to a relative '
              'reduction of about 2.4%. The 95% block-bootstrap interval for the MLP-minus-baseline '
              'difference was −0.0455 to 0.0121. Because the interval includes zero, the experiment does not '
              'establish a reliable improvement over historical frequencies. Logistic regression also had a '
              'lower test Brier score than the baseline, but a corresponding uncertainty interval was not '
              'calculated. The broader hypothesis therefore remains unconfirmed.'],
             ['body',
              'The MLP’s probabilities also showed calibration error. Its mean predicted target-first '
              'probability was 36.3%, compared with an observed target-first share of 43.0%. Observed '
              'target-first rates exceeded mean predicted probabilities in all three populated probability '
              'intervals (Figure 2). The highest interval contained only nine observations, so its estimate '
              'is uncertain.'],
             ['figure', 'calibration_report.png'],
             ['caption',
              'Figure 2. MLP target-first calibration on the test set. Labels show the number of '
              'observations. The dashed line represents perfect calibration.'],
             ['body',
              'All four models assigned time-limit outcomes lower probabilities than at least one other '
              'class for every test observation. As a result, none selected the time-limit outcome as its '
              'most likely prediction, despite 22 actual cases. The MLP correctly identified 91 of 109 '
              'stop-first outcomes and 27 of 99 target-first outcomes. Its macro F1 score of 0.3307 shows '
              'limited performance across the three classes. These findings restrict how confidently the '
              'output can support research watchlists. Further validation and calibration are needed before '
              'using the probabilities to guide trading decisions.'],
             ['body',
              'The 230 test observations came from only 23 shared decision dates, so they provide less '
              'independent evidence than 230 unrelated samples. The study also uses ten surviving stocks, '
              'daily-price assumptions about barrier order, and historical years that overlap earlier '
              'project exploration. These limits reduce confidence that the observed differences will '
              'continue in new market periods.'],
             ['heading', '5.3 Research demo and remaining issues'],
             ['body',
              'The command-line demo accepts a stock symbol, date, and optional model choice. It returns the '
              'model name, actual data date, and three outcome probabilities. An AAPL request for December '
              '31, 2025 using the MLP returned 54.2% for stop first, 18.0% for the time limit, and 27.8% for '
              'target first. One local request took about 3.4 seconds, including program and file loading. '
              'This single timing check does not measure performance under multiple users. All three '
              'existing automated tests passed, covering split separation, ambiguous-bar handling, and valid '
              'model probabilities.'],
             ['body',
              'Some usability issues remain. Unsupported symbols, invalid dates, and insufficient history '
              'produce technical error messages. A request for November 30, 2026 used the latest saved '
              'record from September 29, 2026. The output showed the actual date but gave no explicit '
              'warning about stale data. Users currently read structured text output, and the demo depends '
              'on a frozen dataset. Clear input messages, freshness checks, and an interface designed for '
              'users are needed for wider use.']],
 'conclusions': ['In this individual capstone, I developed a reproducible pipeline to estimate three stock '
                 'trade outcomes within 21 trading sessions. I tested whether price and risk features could '
                 'improve probability forecasts over historical outcome frequencies. Logistic regression and '
                 'the MLP had lower test Brier scores than the baseline, but the MLP’s confidence interval '
                 'included zero. The evidence therefore leaves the hypothesis unconfirmed.',
                 'The most interesting result was that the simple frequency baseline won validation '
                 'selection, while logistic regression had the lowest test Brier score. The neural network’s '
                 'additional complexity gave no clear advantage in this experiment. Another limitation was '
                 'that all models failed to select the time-limit class as their most likely outcome.',
                 'Future work would expand the stock universe using historical membership, include delisted '
                 'stocks, and evaluate newly collected periods with repeated chronological splits. I would '
                 'examine additional features, minority-class performance, and probability calibration. '
                 'Wider deployment would also require automated data updates, clearer error handling, '
                 'freshness checks, monitoring, and a usable interface. The present system provides a '
                 'foundation for further research.'],
 'data': ['I used Yahoo Finance data downloaded through yfinance (Aroussi, n.d.) for ten stocks (AAPL, CAT, '
          'DUK, JNJ, JPM, MSFT, PG, UNP, WMT, and XOM) plus SPY. From January 2, 2015, through December 31, '
          '2025, each symbol has 2,766 sessions, or 30,426 daily records in total. Earlier history supports '
          'the first calculations. A record includes the session date, opening, high, low, and closing '
          'prices, number of shares traded, dividends, splits, and a repair flag. The snapshot contains '
          'adjusted prices. SPY is the benchmark and has no trade labels.',
          'I found no blank fields, duplicate dates, zero-volume records, or dates missing relative to SPY '
          'in the study window. I checked that prices were positive and inside their daily ranges, allowing '
          'a small floating-point tolerance. I did not impute prices. I kept a frozen copy with input '
          'hashes. If a future download has a missing session, the pipeline should check the source and '
          'exclude the affected window until the gap is resolved. The stocks were selected from surviving '
          'companies, so the sample does not represent historical delistings.',
          'The predictors are the 63-session return relative to SPY, the 21-session average price relative '
          'to the 126-session average, annualized volatility over 63 sessions, and a recent average true '
          'range expressed as a percentage of price. The last two are measures of price movement. Volume and '
          'corporate actions are available for data checks but were not predictors.',
          'The training period contains 313 target-first, 392 stop-first, and 125 timeout outcomes. Median '
          'annualized volatility was 23.7%, 18.5%, and 17.4% in those groups. The two volatility measures '
          'had a Spearman correlation of 0.81; market-relative return and trend had a correlation of 0.70. '
          'The features overlap, and the group differences may partly reflect the barrier rules. I therefore '
          'kept the input set small and compared regularized models.'],
 'background': ['López de Prado (2018) described the triple-barrier method for labeling financial events. It '
                'sets an upper price limit, a lower price limit, and a time limit. The first limit reached '
                'determines the outcome. This matters because a stock may finish the period at a higher '
                'price after touching a stop level earlier. Other studies estimate returns over a fixed '
                'period or the probability that a stock will outperform the market (Gu et al., 2020; Krauss '
                'et al., 2017). These approaches answer different questions about the same price history.',
                'McFadden (1974) developed a conditional logit model to estimate the probability of choosing '
                'among several alternatives. Multinomial logistic regression uses a related approach for '
                'classification. It models the log odds of each outcome relative to a reference outcome as a '
                'linear function of the inputs. The predicted probabilities add up to one. A forecast based '
                'on past outcome frequencies assigns the same probabilities to every case. A logit model can '
                'adjust those probabilities when the inputs change.',
                'Breiman (2001) introduced random forests, which combine predictions from many decision '
                'trees. Each tree is built from resampled data, and each split considers a random subset of '
                'predictors. Averaging across trees can make predictions less sensitive to a single tree. '
                'The splits can also capture interactions, such as when the relationship between recent '
                'returns and an outcome changes with volatility. Goodfellow et al. (2016) described how '
                'feedforward neural networks pass inputs through layers. Nonlinear functions in hidden '
                'layers allow the network to learn more complex relationships, and a softmax output can '
                'express the results as probabilities across several outcomes. Rumelhart et al. (1986) '
                'demonstrated how backpropagation could train hidden layers by passing prediction errors '
                'backward through a network. This allows the weights to be adjusted so that hidden units '
                'learn useful representations of the inputs. The procedure provides a foundation for '
                'training multilayer perceptrons.',
                'Gu et al. (2020) compared linear models, trees, and neural networks for estimating stock '
                'returns. Trees and neural networks performed well in their comparisons, and the authors '
                'identified nonlinear interactions between predictors as one reason for the gains. Krauss et '
                'al. (2017) used random forests, gradient-boosted trees, and deep neural networks to '
                'estimate the chance that an S&P 500 stock would outperform the market the next day. These '
                'studies demonstrate how the models have been used with stock data. They leave open how well '
                'these models estimate which trading barrier will be reached first. Krauss et al. also '
                'reported stronger returns from combining the three model families in an ensemble. Their '
                'study evaluated daily market-relative signals and trading returns. Its findings support '
                'examining nonlinear models with financial predictors, while the quality of probabilities '
                'for target, stop, and time-limit outcomes remains a separate empirical question.',
                'Niculescu-Mizil and Caruana (2005) compared probability estimates from several supervised '
                'learning methods and found that calibration improved estimates for some models. If a model '
                'is well calibrated, an outcome assigned a 30% probability should occur about 30% of the '
                'time among similar forecasts. Brier (1950) introduced a score based on squared differences '
                'between predicted probabilities and observed outcomes. Lower scores indicate better '
                'probability forecasts. Two models can pick the same most likely outcome and still earn '
                'different Brier scores because they assign different probabilities.'],
 'method': ['I implemented PaySprint as a supervised classification pipeline in Python using scikit-learn '
            '(Pedregosa et al., 2011). Each observation represents one possible stock trade. The models '
            'estimate the probabilities of reaching the profit target first, reaching the stop first, or '
            'reaching neither level within 21 trading sessions. I compare a historical-frequency baseline, '
            'multinomial logistic regression, a random forest, and a multilayer perceptron (MLP).',
            '4.1 Data preparation and outcome labels',
            'I use the saved adjusted daily prices described in the Data Summary. The pipeline checks that '
            'prices are finite, positive, correctly ordered, and consistent with each session’s range. Each '
            'observation requires at least 126 completed sessions of history and a complete 21-session '
            'outcome window. Observations with incomplete history or missing future sessions are excluded. '
            'Decision dates are spaced 21 trading sessions apart using the SPY calendar.',
            'The four inputs are the stock’s 63-session return relative to SPY, its 21-session average price '
            'relative to its 126-session average, annualized volatility calculated from 63 daily returns, '
            'and average true range as a percentage of the latest closing price. Average true range uses '
            '14-session exponential smoothing over the latest 60 daily bars. The implementation caps this '
            'percentage at 1.7 times the standard deviation of the latest 28 daily percentage returns. All '
            'inputs use information available at the decision close. I retain all four inputs in this '
            'experiment.',
            'The simulated entry occurs at the next session’s opening price. The profit target is 5% above '
            'entry. The stop distance is 1.5 times the average true range percentage, applied to the entry '
            'price. The first barrier reached determines the label. If both barriers are touched during one '
            'session, the opening price is checked first. When their order remains unclear, the stop is '
            'assumed to occur first. If neither barrier is reached, the observation receives the time-limit '
            'label after 21 sessions.',
            '4.2 Model architecture',
            'The baseline assigns probabilities equal to the three outcome frequencies in the training data. '
            'Logistic regression provides a simple model whose probabilities change with the inputs. It uses '
            'an L2 penalty to control coefficient size. The random forest combines decision trees trained on '
            'bootstrap samples (Breiman, 2001). I used 200 trees. It uses Gini impurity to choose splits and '
            'considers two of the four predictors at each split. Each leaf must contain at least ten '
            'training observations. These limits help control complexity in a small dataset.',
            'The MLP has four input units, two fully connected hidden layers with 32 and 16 neurons, and '
            'three output units. Both hidden layers use ReLU activation. The output uses softmax to produce '
            'probabilities that sum to one. This small network can learn nonlinear relationships between '
            'trend and risk measures while keeping the number of parameters manageable. L2 regularization '
            'limits large weights (Goodfellow et al., 2016). The layer sizes are fixed across the '
            'optimization trials.',
            '4.3 Training and optimization',
            'I split the observations chronologically. Training covers decision dates in 2015–2021, '
            'validation covers 2022–2023, and testing covers 2024–2025. All stocks from the same decision '
            'date stay together. I remove training or validation observations whose full outcome window '
            'reaches the next split. This leaves 830 training observations, 230 validation observations, and '
            '230 test observations. For logistic regression and the MLP, I fit a standard scaler on the '
            'training set and apply those same means and standard deviations to later data.',
            'Logistic regression minimizes penalized multinomial log loss using the L-BFGS solver, with a '
            'maximum of 500 iterations. The MLP minimizes cross-entropy loss with an L2 penalty using Adam, '
            'an initial learning rate of 0.001, and batches of 64 observations. Training is capped at 500 '
            'epochs. It can finish earlier when training loss stops improving under the tolerance of 0.0001 '
            'and the ten-epoch no-improvement setting. Training observations are shuffled between epochs. '
            'The random seed is 590 for reproducible forest and MLP training.',
            'I explored logistic regression C values of 0.1, 1, and 10, where smaller values give stronger '
            'regularization. I explored forest maximum depths of 3, 6, and 10, and MLP L2 penalty values of '
            '0.01, 0.1, and 1. For each model family, I retained the configuration with the lowest '
            'validation Brier score. The retained settings are C = 0.1, a forest depth of 3, and an MLP '
            'penalty of 1. The pipeline also uses validation Brier score to choose its default model. Each '
            'retained model remains fitted on the training set for the later test evaluation.',
            '4.4 Evaluation and reproducibility',
            'The primary measure is the multiclass Brier score (Brier, 1950). For each observation, I sum '
            'the squared differences between the three predicted probabilities and the observed outcome '
            'indicators, then average across observations. I also calculate log loss, macro F1, and a '
            'confusion matrix. A reliability plot compares predicted target-first probabilities with '
            'observed frequencies in five probability intervals.',
            'To estimate uncertainty in the MLP’s Brier-score difference from the frequency baseline, I '
            'average the paired differences within each decision date. I then use 5,000 circular '
            'block-bootstrap samples with blocks of four consecutive decision dates to form a 95% interval. '
            'The pipeline saves model settings, predictions, training loss history, software version, and '
            'input-file hashes. Model comparisons and performance values are reported in the Results '
            'section.'],
 'refs': ['Aroussi, R. (n.d.). yfinance documentation. Retrieved October 26, 2026, from '
          'https://ranaroussi.github.io/yfinance/',
          'Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection '
          'bias, backtest overfitting and non-normality. '
          'https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf',
          'Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. '
          'https://doi.org/10.1023/A:1010933404324',
          'Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather '
          'Review, 78(1), 1–3. https://doi.org/fp62r6',
          'Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press. '
          'https://www.deeplearningbook.org/',
          'Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. The Review of '
          'Financial Studies, 33(5), 2223–2273. https://doi.org/10.1093/rfs/hhaa009',
          'Krauss, C., Do, X. A., & Huck, N. (2017). Deep neural networks, gradient-boosted trees, random '
          'forests: Statistical arbitrage on the S&P 500. European Journal of Operational Research, 259(2), '
          '689–702. https://doi.org/10.1016/j.ejor.2016.10.031',
          'López de Prado, M. (2018). Advances in financial machine learning. Wiley.',
          'McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka '
          '(Ed.), Frontiers in econometrics (pp. 105–142). Academic Press.',
          'Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised '
          'learning. In Proceedings of the 22nd International Conference on Machine Learning (pp. 625–632). '
          'https://doi.org/10.1145/1102351.1102430',
          'Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., '
          'Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, '
          'M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of '
          'Machine Learning Research, 12, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html',
          'Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by '
          'back-propagating errors. Nature, 323, 533–536. https://doi.org/10.1038/323533a0']}


def format_run(run, size=12, bold=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = bold


def add_text(document, text, style, kind="body"):
    paragraph = document.add_paragraph(style=style)
    paragraph.paragraph_format.line_spacing = 1.1
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.widow_control = True
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = paragraph.add_run(text)
    format_run(run)
    if kind == "subheading":
        run.bold = True
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.space_before = Pt(8)
        paragraph.paragraph_format.space_after = Pt(4)
    if kind == "caption":
        run.font.size = Pt(10.5)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.keep_together = True
    return paragraph


def add_heading(document, text, prototype):
    element = deepcopy(prototype)
    document._body._body.insert(len(document._body._body) - 1, element)
    from docx.text.paragraph import Paragraph
    paragraph = Paragraph(element, document._body)
    paragraph.clear()
    run = paragraph.add_run(text)
    format_run(run, size=14, bold=True)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_comparison_table(document, metrics):
    table = document.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = [1.08, 0.74, 0.70, 0.73]
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    rows = [["Model", "Validation\nBrier", "Test\nBrier", "Test\nmacro F1"]]
    for key, label in [
        ("Frequency", "Historical\nfrequency"),
        ("Logistic", "Logistic\nregression"),
        ("Forest", "Random\nforest"),
        ("MLP", "MLP"),
    ]:
        model = metrics["metrics"][key]
        rows.append([
            label, f'{model["validation_brier"]:.4f}',
            f'{model["test_brier"]:.4f}', f'{model["macro_f1"]:.4f}',
        ])
    for values in rows[1:]:
        table.add_row()
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        item = OxmlElement("w:" + edge)
        for key, value in (("val", "single"), ("sz", "4"), ("color", "D9D9D9")):
            item.set(qn("w:" + key), value)
        borders.append(item)
    table._tbl.tblPr.append(borders)
    for index, (row, values) in enumerate(zip(table.rows, rows)):
        row_properties = row._tr.get_or_add_trPr()
        row_properties.append(OxmlElement("w:cantSplit"))
        if index == 0:
            row_properties.append(OxmlElement("w:tblHeader"))
        for column, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[column])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = value
            margins = OxmlElement("w:tcMar")
            for edge, size in (("top", "65"), ("bottom", "65"), ("left", "55"), ("right", "55")):
                margin = OxmlElement("w:" + edge)
                margin.set(qn("w:w"), size)
                margin.set(qn("w:type"), "dxa")
                margins.append(margin)
            cell._tc.get_or_add_tcPr().append(margins)
            if index == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E7E6E6")
                cell._tc.get_or_add_tcPr().append(shading)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if column == 0 else WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                for run in paragraph.runs:
                    format_run(run, size=10, bold=index == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "PaySprint_Final_Report.docx")
    args = parser.parse_args()
    metrics = json.loads((ROOT / "results/metrics.json").read_text())
    diagnostics = json.loads((ROOT / "results/training_diagnostics.json").read_text())
    document = Document(ROOT / "materials/Report_Template.docx")
    body_style = document.paragraphs[8].style
    heading_prototype = deepcopy(next(
        p._p for p in document.paragraphs if p.style.name == "Heading 1"
    ))
    # Preserve the supplied title block and its transition into two columns.
    for paragraph in list(document.paragraphs)[5:]:
        paragraph._p.getparent().remove(paragraph._p)

    add_heading(document, "ABSTRACT", heading_prototype)
    add_text(document, CONTENT["abstract"], body_style)
    add_heading(document, "KEYWORDS", heading_prototype)
    add_text(document, "Stock trade outcomes, probability prediction, neural networks, chronological validation.", body_style)
    for heading, section in [
        ("1  Introduction", "intro"),
        ("2  Data Summary", "data"),
        ("3  Background Information", "background"),
        ("4  Methodology", "method"),
    ]:
        add_heading(document, heading, heading_prototype)
        for text in CONTENT[section]:
            kind = "subheading" if text.startswith(("4.1 ", "4.2 ", "4.3 ", "4.4 ")) else "body"
            add_text(document, text, body_style, kind)

    add_heading(document, "5  Results", heading_prototype)
    for kind, text in CONTENT["results"]:
        if kind == "table":
            caption = add_text(document, text, body_style, "caption")
            caption.paragraph_format.keep_with_next = True
            add_comparison_table(document, metrics)
        elif kind == "figure":
            paragraph = add_text(document, "", body_style)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.add_run().add_picture(str(ROOT / "results" / text), width=Inches(3.25))
        else:
            add_text(document, text, body_style, "subheading" if kind == "heading" else kind)
    add_heading(document, "6  Conclusion", heading_prototype)
    for text in CONTENT["conclusions"]:
        add_text(document, text, body_style)
    add_heading(document, "Works Cited", heading_prototype)
    for reference in CONTENT["refs"]:
        paragraph = add_text(document, reference, body_style)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Inches(0.15)
        paragraph.paragraph_format.first_line_indent = Inches(-0.15)
        paragraph.paragraph_format.keep_together = True
        italic_titles = (
            "yfinance documentation",
            "The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting and non-normality",
            "Machine Learning, 45",
            "Monthly Weather Review, 78",
            "Deep learning",
            "The Review of Financial Studies, 33",
            "European Journal of Operational Research, 259",
            "Advances in financial machine learning",
            "Frontiers in econometrics",
            "Proceedings of the 22nd International Conference on Machine Learning",
            "Journal of Machine Learning Research, 12",
            "Nature, 323",
        )
        for title in italic_titles:
            if title in reference:
                before, matched, after = reference.partition(title)
                paragraph.clear()
                for part, italic in ((before, False), (matched, True), (after, False)):
                    run = paragraph.add_run(part)
                    format_run(run)
                    run.italic = italic
                break
    document.core_properties.author = "Quang Tran"
    document.core_properties.title = "PaySprint Stock Trade Outcome Prediction"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document.save(args.output)
    print(args.output)
    print(f'Saved MLP training epochs: {diagnostics["training_curve"]["epochs"]}')


if __name__ == "__main__":
    main()

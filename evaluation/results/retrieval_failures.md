# Retrieval failures - hybrid 0.8 BM25 / 0.2 vector + table prior x2.5

12 of 40 answerable questions miss the top 5. Of these, gold ranks 6-20 for 5 ('near': a better ordering would fix them) and is outside the top 20 for 7 ('far': the candidate pool lacks it).
Chunk type of all gold chunks: {'table': 176, 'text': 2}
Section of all gold chunks: {'Item 8. FINANC': 46, '': 43, 'Item 8': 17, 'Item 7. MANAGE': 16, 'Item 16. Form ': 16, 'Item 7': 12, 'Item 15. Exhib': 11, 'Item 7. Manage': 9}
Questions whose gold text is not in the corpus (cannot be hit by any configuration): 4 - xq_ADBE_003, xq_ADBE_009, xq_ADBE_019, xq_ADBE_022

### fb_08286 (reported_fact) - first gold rank: 12
Q: By drawing conclusions from the information stated only in the income statement, what is Amazon's FY2019 net income attributable to shareholders (in USD millions)?
Gold: year ended december 31, 2017 2018 2019 net product sales $118,573 $141,915 $160,408 net se
Gold chunk(s): table | FY2019 |  | (in millions, except per share data) [TABLE] Year Ended December 31, 2017 | 2018 | 2019 Net product sales | $1
Retrieved instead:
  1. table | FY2019 |  | Information on reportable segments and reconciliation to consolidated net income (loss) is as follows (in mill
  2. table | FY2019 |  | [TABLE] (2) | Relates primarily to deferred tax assets that would only be realizable upon the generation of ne
  3. table | FY2019 |  | (in millions) [TABLE] Year Ended December 31, 2017 | 2018 | 2019 CASH, CASH EQUIVALENTS, AND RESTRICTED CASH, 

### fb_08135 (calculation) - first gold rank: 11
Q: What is Amazon's year-over-year change in revenue from FY2016 to FY2017 (in units of percents and round to one decimal place)? Calculate what was asked by utilizing the line items clearly shown in the statement of income
Gold: year ended december 31, 2015 2016 2017 net product sales $79,268 $94,665 $118,573 net serv
Gold chunk(s): table | FY2017 |  | (in millions, except per share data) [TABLE] Year Ended December 31, 2015 | 2016 | 2017 Net product sales | $7
Retrieved instead:
  1. table | FY2017 |  | (in millions): [TABLE] Twelve Months Ended December 31, 2016 | 2017 Net sales | $152,283 | $187,890 Net income
  2. table | FY2017 |  | The items accounting for differences between income taxes computed at the federal statutory rate and the provi
  3. table | FY2017 |  | [TABLE] • | variability in revenue and income from entering into, amending, or terminating such agreements or 

### fb_00552 (reported_fact) - first gold rank: 21
Q: Has Microsoft increased its debt on balance sheet between FY2023 and the FY2022 period?
Gold: total current liabilities 104,149 95,082 long-term debt 41,990 47,032 long-term income tax
Gold chunk(s): table | FY2023 | Item 8 | SHEETS [TABLE] (In millions) Total current liabilities | 104,149 | 95,082 Long-term debt | 41,990 | 47,032 Lon
Retrieved instead:
  1. table | FY2023 | Item 8 | The components of debt were as follows: [TABLE] (In millions, issuance by calendar year) | Maturities (calenda
  2. table | FY2022 | Item 8 | [TABLE] (a) | In March 2021 and June 2020, we exchanged a portion of our existing debt at a premium for cash a
  3. table | FY2022 | Item 8 | The following table outlines maturities of our long-term debt, including the current portion, as of June 30, 2

### fb_00757 (reported_fact) - first gold rank: 13
Q: Did AMD report customer concentration in FY22?
Gold: of our consolidated net revenue for the year ended december 31, 2022. sales to this custom
Gold chunk(s): text | FY2022 | Item 1 | We work closely with our customers to define product features, performance and timing of new products so that 
Retrieved instead:
  1. table | FY2022 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | The following table summarizes sales to major customers that accounted for at least 10% of the Company’s conso
  2. table | FY2022 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | Table of Contents [TABLE] Business Combination Description of the Matter | During fiscal year 2022, the Compan
  3. table | FY2022 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | Acquisition-related intangibles as of December 31, 2022 were as follows: [TABLE] Weighted-average Remaining Us

### fb_06655 (calculation) - first gold rank: 6
Q: What is Amazon's FY2017 days payable outstanding (DPO)? DPO is defined as: 365 * (average accounts payable between FY2016 and FY2017) / (FY2017 COGS + change in inventory between FY2016 and FY2017). Round your answer to 
Gold: year ended december 31, 2015 2016 2017 net product sales $79,268 $94,665 $118,573 net serv || december 31, 2016 2017 assets current assets: cash and cash equivalents $19,334 $20,522 ma
Gold chunk(s): table | FY2017 |  | (in millions, except per share data) [TABLE] Year Ended December 31, 2015 | 2016 | 2017 Net product sales | $7 ;; table | FY2017 |  | (in millions, except per share data) [TABLE] December 31, 2016 | 2017 ASSETS Current assets: Cash and cash equ
Retrieved instead:
  1. table | FY2017 |  | _______________________ [TABLE] (3) | The operating cycle is the number of days of sales in inventory plus the
  2. table | FY2017 |  | [TABLE] (2) | Working capital consists of accounts receivable, inventory, and accounts payable. [/TABLE]
  3. table | FY2017 |  | ___________________ [TABLE] (1) | Beginning in 2016, stock-based compensation expense was recorded to cost of 

### fb_07507 (calculation) - first gold rank: not in top 60
Q: What is Adobe's year-over-year change in unadjusted operating income from FY2015 to FY2016 (in units of percents and round to one decimal place)? Give a solution to the question by using the income statement.
Gold: years ended december 2, 2016 november 27, 2015 november 28, 2014 revenue: subscription $4,
Gold chunk(s): table | FY2016 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | (In thousands, except per share data) [TABLE] Years Ended December 2, 2016 | November 27, 2015 | November 28, 
Retrieved instead:
  1. table | FY2016 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Provision for Income Taxes (dollars in millions) [TABLE] Fiscal 2016 | Fiscal 2015 | Fiscal 2014 | % Change 20
  2. table | FY2016 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Non-Operating Income (Expense), Net (dollars in millions) [TABLE] Fiscal 2016 | Fiscal 2015 | Fiscal 2014 | % 
  3. table | FY2016 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | consisted of the following (in thousands): [TABLE] 2016 | 2015 | 2014 Domestic | $805,749 | $589,371 | $191,56

### fb_00563 (cross_period) - first gold rank: 6
Q: From FY21 to FY22, excluding Embedded, in which AMD reporting segment did sales proportionally increase the most?
Gold: year ended december 31, 2022 december 25, 2021 (in millions) net revenue: data center $6,0
Gold chunk(s): table | FY2022 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | The following table provides a summary of net revenue and operating income (loss) by segment for 2022 and 2021
Retrieved instead:
  1. table | FY2022 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | million, respectively, and was assigned to reporting units within the following reportable segments: [TABLE] D
  2. table | FY2021 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | The following table summarizes sales to major customers that accounted for at least 10% of the Company’s conso
  3. table | FY2021 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | The following table provides a summary of net revenue and operating income (loss) by segment for 2021 and 2020

### xq_ADBE_003 (reported_fact) - first gold rank: not in top 60
Q: What was Adobe's total revenue in fiscal 2023?
Gold: 19,409,000
Gold chunk(s): none found in corpus
Retrieved instead:
  1. table | FY2023 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | Total stock-based compensation costs included in our Consolidated Statements of Income for fiscal 2023, 2022 a
  2. table | FY2023 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Operating Expenses [TABLE] (dollars in millions) | 2023 | 2022 | 2021 | % Change 2023-2022 Research and develo
  3. table | FY2023 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | Our segment revenue and results for fiscal 2023, 2022 and 2021 were as follows: [TABLE] (dollars in millions) 

### xq_ADBE_009 (reported_fact) - first gold rank: not in top 60
Q: What was Adobe's gross profit in fiscal 2023?
Gold: 17,055,000
Gold chunk(s): none found in corpus
Retrieved instead:
  1. table | FY2023 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | Our segment revenue and results for fiscal 2023, 2022 and 2021 were as follows: [TABLE] (dollars in millions) 
  2. table | FY2023 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | (In millions, except per share data) [TABLE] Years Ended December 1, 2023 | December 2, 2022 | December 3, 202
  3. table | FY2023 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | During fiscal 2023 and 2022, the aggregate changes in our total gross amount of unrecognized tax benefits were

### xq_ADBE_019 (calculation) - first gold rank: not in top 60
Q: By what percentage did Adobe's total revenue change between fiscal 2020 and fiscal 2021?
Gold: 15,785,000 || 12,868,000
Gold chunk(s): none found in corpus
Retrieved instead:
  1. table | FY2021 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Cost of Revenue [TABLE] (dollars in millions) | 2021 | 2020 | 2019 | % Change 2021-2020 Subscription | $1,374 
  2. table | FY2021 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Operating Expenses [TABLE] (dollars in millions) | 2021 | 2020 | 2019 | % Change 2021-2020 Research and develo
  3. table | FY2021 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Revenue [TABLE] (dollars in millions) | 2021 | 2020 | 2019 | % Change 2021-2020 Subscription | $14,573 | $11,6

### xq_QCOM_019 (calculation) - first gold rank: not in top 60
Q: By what percentage did Qualcomm's total revenue change between fiscal 2022 and fiscal 2023?
Gold: 35,820 || 44,200
Gold chunk(s): table | FY2022 | Item 7. Management | Results of Operations [TABLE] Revenues (in millions) 2022 | 2021 | Change Equipment and services | $37,171 | $ ;; table | FY2022 | Item 16. Form 10-K Summary | (In millions, except per share data) [TABLE] Year Ended September 25, 2022 | September 26, 2021 | September 27
Retrieved instead:
  1. table | FY2023 | Item 7. Management | Discontinued Operations (in millions) [TABLE] 2023 | 2022 | Change Discontinued operations, net of income taxe
  2. table | FY2022 | Item 7. Management | The increase in revenues in fiscal 2022 was primarily due to $10.4 billion in higher equipment and services re
  3. table | FY2023 | Item 16. Form 10-K Summary | QCT revenue streams were as follows (in millions): [TABLE] 2023 | 2022 | 2021 Handsets (1) | $22,570 | $28,815

### xq_ADBE_022 (calculation) - first gold rank: not in top 60
Q: By what percentage did Adobe's net income change between fiscal 2020 and fiscal 2021?
Gold: 4,822,000 || 5,260,000
Gold chunk(s): none found in corpus
Retrieved instead:
  1. table | FY2021 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Non-Operating Income (Expense), Net [TABLE] (dollars in millions) | 2021 | 2020 | 2019 | % Change 2021-2020 In
  2. table | FY2021 | Item 7. MANAGEMENT’S DISCUSSION AND ANAL | Provision for (Benefit from) Income Taxes [TABLE] (dollars in millions) | 2021 | 2020 | 2019 | % Change 2021-2
  3. table | FY2021 | Item 8. FINANCIAL STATEMENTS AND SUPPLEM | Non-operating income (expense) for fiscal 2021, 2020 and 2019 included the following: [TABLE] (in millions) | 

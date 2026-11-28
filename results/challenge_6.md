# Challenge 6: Ambiguous Query Handling

- **Query:** "What's happening with the banks?"
- **Difficulty:** 4/5
- **Run date:** November 18, 2026
- **Scope used for this analysis:** U.S. FDIC-insured banking industry
- **Report type:** Focused sector analysis; not investment advice

## Disambiguation Logic Documentation

### Why the query is ambiguous

"The banks" could mean a particular institution, banks in a country or region, a bank type, or the banking sector overall. "What's happening" could refer to earnings, rates and margins, credit quality, regulation, failures, deposits, or recent news. The query contains no institution, geography, time range, or issue.

### Resolution path

1. `node_analyze_query` detects this broad banking-sector wording when no company/ticker or specific banking issue is identified. It marks the query `ambiguous` and leaves the company list empty rather than searching memory for a fabricated `UNKNOWN` ticker.
2. The graph routes ambiguous queries through `node_disambiguate_query` before memory precheck, as required by the architecture's request-response flow (§12.1).
3. The disambiguation prompt asks the LLM to choose either `clarify` (at most two questions) or `assume` (with a reason for each assumption). The result parser validates the strategy, question count, assumption fields, and resolved query.
4. If the LLM asks questions but no response is available in this one-shot run, the graph continues only with a provisional, explicitly documented scope. If disambiguation itself fails, it logs the failure, asks the two key questions, and limits the resolved query to a general sector overview.
5. The resolved query, strategy, questions, and assumptions are passed to planning and appended to the final report under **Query Scope and Disambiguation**.

### Assumptions for this report

- **Geography:** U.S. insured institutions, because the latest official aggregate data located for this run are from the U.S. FDIC.
- **Population:** the FDIC-insured industry, not every bank, fintech, credit union, or non-U.S. institution.
- **Time period:** the latest published FDIC quarter available on November 18, 2026 (Q2 2026), supplemented by the Federal Reserve's November 2026 Financial Stability Report.
- **Meaning of "what's happening":** current industry earnings, balance-sheet trends, asset quality, funding/liquidity, and material risks; not a prediction about an individual bank.

The user could narrow the scope by specifying a country, bank, period, or topic. This document distinguishes the local graph validation from the authored reference analysis: the graph integration tests use mocked LLM/tool responses and no paid API was called. The 5–7 page section below is a **reference analysis based on public FDIC and Federal Reserve publications**, not an output produced by a live agent run.

---

# Focused Banking-Sector Analysis

## Page 1 of 6 - Executive Summary and Evidence Boundary

### Executive summary

The latest published U.S. banking-industry data available for this report show improving aggregate earnings and credit indicators, continued loan and deposit growth, and strong reported capital and liquidity. The picture is constructive at the industry level, but it is not uniformly comfortable. Unrealized securities losses remain material, the mix of new deposits matters, some commercial real estate (CRE) exposures remain weaker than their pre-pandemic baseline, and funding conditions can change quickly if market rates or depositor behavior shifts.

The FDIC's Q2 2026 Quarterly Banking Profile covers 4,238 insured commercial banks and savings institutions. These institutions reported $90.1 billion in quarterly net income, up $9.7 billion (12.0%) from Q1, and a 1.37% return on assets (ROA). The FDIC attributes the increase to higher noninterest income and securities gains, with contributions from net interest income and lower provisions; higher expenses offset part of the improvement [1]. This makes the earnings headline positive, but the composition matters: a portion of the quarter's increase came from securities gains described by the FDIC as primarily one-time equity-security transactions.

Loan balances grew 1.8% quarter over quarter and 6.8% year over year. Deposits increased 0.8%, the eighth consecutive quarterly increase. Industry past-due and nonaccrual loans and net charge-offs both declined from Q1. These measures point to broad resilience, not proof that each portfolio or institution is healthy. In particular, aggregate figures can conceal concentrated exposures at smaller firms or in specific geographies.

The Federal Reserve's November 2026 Financial Stability Report also describes the banking system as sound and resilient. It reports high regulatory capital, easing lending standards, and generally strong credit performance, while noting that fair-value losses on bank securities remained sizable and funding vulnerabilities deserve monitoring [2].

### Evidence boundary

The FDIC's Q2 profile is the latest quarter used here; this is a point-in-time account, not live monitoring. The FDIC's aggregate measures do not identify the condition of a named bank. The report does not infer a crisis, a buy/sell/hold view, or future returns. Where the sources indicate a risk, the analysis describes the transmission channel and what data would be needed to test it.

---

## Page 2 of 6 - Earnings, Margins, and Balance-Sheet Growth

### Profitability is improving, but inspect the mix

Industry net income rose 12.0% sequentially to $90.1 billion. The reported drivers were noninterest income up $5.5 billion (6.1%), securities gains up $5.5 billion, and net interest income up $5.3 billion (2.8%); noninterest expense rose $4.4 billion (2.8%), partially offsetting those gains. Credit-loss provisions declined by $2.1 billion to $19.3 billion [1]. The first distinction for an analyst is between recurring income and volatile or one-off contributors. Net interest income and sustainable fee revenue are more informative about operating capacity than a transaction-driven securities gain.

Net interest margin (NIM) increased one basis point quarter over quarter to 3.32%, six basis points above the year-earlier quarter. Community-bank NIM reached 3.81%, up 10 basis points quarter over quarter [1]. These are aggregate ratios: institutions have different asset repricing schedules, deposit betas, hedges, loan mixes, and funding costs. A small industry-wide NIM increase does not mean every bank's spread improved. To distinguish winners from laggards, compare bank-level interest income and expense, deposit costs, and asset yield across multiple quarters.

The FDIC reports that the yield on earning assets increased slightly more than the cost of funds in Q2, which explains the industry's one-basis-point margin expansion. That is a narrow positive, not evidence that deposit competition has ended. If deposit costs reprice upward faster than loans and securities, the spread can contract even while loan growth remains strong.

### Growth supports revenue but uses capacity

Total loans increased 1.8% in Q2 and 6.8% year over year, with growth across portfolios. Commercial and industrial loans and loans to nondepository financial institutions contributed the largest dollar increases among the reported categories [1]. Growth can support future interest income, but it also increases exposure to borrower leverage, underwriting quality, and funding needs. The expansion is most useful when loan pricing compensates for duration, credit, and liquidity risk.

An appropriate follow-up is to compare loan growth with deposit growth, charge-offs, criticized assets, and allowance coverage at the same institution. Sector growth is encouraging; it cannot substitute for that matched, bank-specific review.

---

## Page 3 of 6 - Credit Quality and Commercial Real Estate

### Aggregate credit indicators improved

The FDIC's industry past-due and nonaccrual rate declined nine basis points quarter over quarter to 1.44%. The quarterly net charge-off rate declined two basis points to 0.57%, and the allowance-to-noncurrent-loans reserve coverage ratio increased to 172.7% [1]. The Federal Reserve separately reports that delinquency rates declined across a range of loan categories and that lending standards had eased from their 2023 peaks; for several categories, standards were below their post-2011 historical medians by July 2026 [2].

These are favorable observations, but credit quality is a lagging indicator. A portfolio can show low current delinquencies while newer loans are still seasoning or while borrowers are benefiting from temporary liquidity. Easing standards can expand access to credit and support economic activity, but it can also reduce the margin of safety if underwriting loosens faster than borrower cash flows improve.

### CRE remains a differentiated risk

The FDIC reports improvement in non-owner-occupied nonfarm, nonresidential CRE delinquency among banks with more than $250 billion in assets: the rate declined for a seventh consecutive quarter to 3.08%, below the 4.99% peak in Q3 2024. The same rate remained above the 0.59% pre-pandemic average (Q1 2015-Q4 2019). The FDIC notes that these large banks hold lower concentrations of such loans relative to assets and capital than smaller banks, which mitigates the aggregate risk [1].

This is not a blanket resolution of CRE risk. Refinancing costs, occupancy, property values, borrower equity, maturity schedules, and local supply can differ sharply by property type and region. The FDIC's industry-wide PDNA volume for non-owner-occupied CRE declined $2.0 billion (8.9%) in the quarter, yet a declining aggregate can coexist with stressed individual loans. Community banks' longer-term loans and securities were 43.2% of assets, versus 33.0% for the overall industry, an indication that size groups have different balance-sheet profiles [1].

### What to test next

For any institution, break CRE into office, multifamily, retail, industrial, and other property types; examine loan-to-value and debt-service coverage; identify upcoming maturities; and compare reserves with delinquent and criticized balances. Do not equate an improving portfolio average with a conclusion about a single lender. This report has no institution-level loan tape and makes no claim that any specific bank is insulated.

---

## Page 4 of 6 - Deposits, Liquidity, and Interest-Rate Sensitivity

### Deposit growth is not the whole funding story

Domestic deposits rose 0.8% in Q2, extending the industry's increase to eight consecutive quarters. The FDIC says estimated uninsured domestic deposits accounted for all of the quarterly increase, while insured deposits declined slightly. Nondeposit liabilities also rose, driven by Federal Home Loan Bank advances and other borrowing [1]. Deposit growth is therefore positive in quantity but deserves attention to composition, concentration, and cost. Uninsured and rate-sensitive balances can behave differently from stable insured retail deposits.

The Federal Reserve's November report says funding risks for most banks remained moderate; uninsured deposits as a share of assets were materially below 2022 peaks. Most banks maintained high liquidity, and large-bank liquidity coverage ratios were about 120% of requirements. However, the aggregate high-quality-liquid-assets-to-short-term-debt ratio continued to decline for large banks, even as it remained in the upper half of the historical distribution for all bank groups. The Fed also notes that large banks' short-term wholesale funding was near its highest level in roughly a decade, though below pre-2009 peaks [2].

These statements are compatible: funding risk can be moderate today and still be a key monitoring item. A bank with concentrated uninsured deposits, large unrealized losses, and limited immediately available liquidity can be more vulnerable to confidence shocks than an industry average suggests. Funding sources must be evaluated alongside asset liquidity and depositor behavior.

### Securities losses and rate moves

At Q2 end, FDIC-insured institutions' total unrealized securities losses were $326.7 billion, or 5.5% of amortized cost, slightly higher than Q1 but below the year-earlier 6.8% [1]. The Federal Reserve estimates the fair values of banks' available-for-sale and held-to-maturity securities were roughly $330 billion below combined book value in Q2. It also notes that medium- and longer-term yields rose markedly through late October 2026, potentially placing additional downward pressure on fair values [2].

Unrealized losses do not automatically equal realized losses: accounting classification, hedges, funding pressure, and the ability to hold assets to maturity matter. But if deposit outflows force sales, mark-to-market losses can become realized and pressure capital or confidence. The correct question is not simply "How large are losses?" but "Can this institution fund itself without selling assets at stressed prices?"

---

## Page 5 of 6 - Risk Map, Scenarios, and Monitoring

### Main channels to monitor

| Channel | Current evidence | How it could worsen | Useful next indicators |
|---|---|---|---|
| Earnings quality | Q2 income rose; securities gains and noninterest income contributed materially [1]. | One-off gains fade; expenses or provisions rise; deposit costs outpace asset yields. | Core net interest income, fee mix, expense growth, deposit beta, forward guidance. |
| Credit and CRE | Aggregate delinquency and charge-off rates eased; some CRE stress remains above pre-pandemic levels [1]. | Refinancing, vacancy, or falling collateral values weaken debt service and recovery values. | Maturity ladders, criticized loans, charge-offs, reserves, property-type and regional exposure. |
| Funding | Deposits grew, but estimated uninsured deposits supplied the increase; borrowings also rose [1]. | A confidence shock accelerates withdrawals or raises replacement-funding costs. | Uninsured-deposit concentration, liquidity buffers, pledged collateral, contingency funding. |
| Interest-rate sensitivity | Securities losses remain large; longer yields rose after Q2 [1][2]. | More losses, deposit repricing, or outflows force asset sales or compress margins. | Economic value of equity, duration gap, hedges, unrealized loss trend, deposit costs. |
| Nonbank interconnections | Loans to nondepository financial institutions grew [1]. | Borrower stress or opaque leverage transmits losses to lenders. | Counterparty concentration, collateral, covenants, commitment utilization. |

### Scenarios, not predictions

**Base case:** Loan demand and deposits continue to grow at a moderate pace, credit losses remain contained, and earnings remain supported by net interest income and fee activity. This is consistent with the Q2 aggregate data, but depends on current conditions persisting.

**Margin-compression case:** Deposit competition lifts funding costs faster than loan yields reset. Net interest margin contracts, especially at firms with rate-sensitive funding or less ability to reprice assets. The Q2 NIM improvement is only one basis point at the industry level, so the buffer may be thin for some banks.

**Credit-deterioration case:** CRE refinancing or weaker borrower cash flows lift delinquencies and provisions. Losses appear first in specific portfolios, not necessarily in total-industry ratios. Banks with concentrated exposures, weaker collateral, or less reserve coverage face greater pressure.

**Liquidity-stress case:** Depositors move funds quickly while securities remain below book value. A bank may need to pay more for replacement deposits, borrow against collateral, or sell assets. This scenario couples funding and market risk; neither the capital ratio nor aggregate deposit growth alone settles it.

### Dashboard for a follow-up run

Track quarterly changes in NIM, core net interest income, uninsured deposits, wholesale funding, HQLA versus short-term liabilities, unrealized AFS/HTM losses, CRE maturities, past-due loans, charge-offs, and reserve coverage. At the sector level, compare FDIC trends with Federal Reserve stability assessments; at the bank level, use regulatory filings and institution disclosures. Escalate only when multiple independent indicators deteriorate together.

---

## Page 6 of 6 - Assessment, Limitations, and Sources

### Overall assessment

The evidence supports a measured conclusion: U.S. banks were profitable and broadly resilient in the latest available FDIC quarter, with higher aggregate earnings, positive loan and deposit growth, and improving aggregate asset-quality measures. Supervisors' reported capital and liquidity assessments are also supportive. The risks are not absent; they are concentrated in the transmission from market rates and funding to securities values and margins, and in the uneven quality and refinancing profile of credit exposures such as CRE.

The word "banks" should not be treated as a single balance sheet. A large diversified institution, a community bank with a concentrated CRE book, and a bank reliant on a narrow set of uninsured depositors can have different risk profiles even when the industry average is stable. A stronger answer to the user's next question would identify a country, one or more banks, and whether the concern is earnings, safety, rates, credit, or recent events.

### Limitations

- The FDIC aggregates relate to insured U.S. institutions; they do not represent every bank worldwide or the entire financial system.
- Q2 2026 is the latest FDIC quarter used here as of November 18, 2026. It is not a real-time update, and post-quarter developments can change conclusions.
- Sector averages conceal institution, region, depositor, and asset-class concentrations.
- This is a concise synthesis of selected official publications, not a reconstruction of every table in the QBP or Financial Stability Report.
- The local code-path test uses a mock LLM and mocked tool response. It validates routing, parsing, propagation of scope, and report disclosure; it does not demonstrate that an LLM will always choose the same assumptions or that live tools return these source data.
- This analysis is not a credit rating, solvency opinion, or investment recommendation.

### Sources

1. Federal Deposit Insurance Corporation, [Quarterly Banking Profile - Second Quarter 2026](https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-q2-2026), and [FDIC statement with accompanying charts](https://www.fdic.gov/news/speeches/2026/fdic-quarterly-banking-profile-second-quarter-2026), August 25, 2026.
2. Board of Governors of the Federal Reserve System, [Financial Stability Report - November 2026](https://www.federalreserve.gov/publications/files/financial-stability-report-20261113.pdf), November 13, 2026, especially the sections on leverage, banks, and funding risks.

---

## Local Challenge 6 Validation

- Focused test command: `.venv/bin/python -m pytest -q tests/test_disambiguation.py tests/test_core_reliability.py`
- Result: **11 passed** across the disambiguation and core reliability test files.
- The graph integration test invokes the real graph with a mocked disambiguator, planner, executor, verifier, context manager, and web-search result. It checks that the resolved query reaches planning and that assumptions appear in the final report.
- No paid financial-data or LLM APIs were called during the local test.

# Presentation Script: Query-Specific Lenses for Late-Interaction Retrieval

Script for `slide_main_DL.pdf` (21 slides). Slides 1–16 make up the main talk. Slides 17–21 are backup for questions.

Times are suggestions for a talk of about 15 minutes. Text in *[brackets]* is a stage direction, not something to say.

Each slide has two parts. The main text is what to say. **Insights** are extra analysis for answering questions or adding depth; they are not meant to be read aloud in full. Every number in the insights comes either from the slide itself (with the calculation stated) or from the project's measured results.

---

## Slide 1: Title (≈ 0:30)

Good morning, everyone. Our project is called **"Query-Specific Lenses for Late-Interaction Retrieval."** In short, we took QuARI, a method that adapts retrieval to each query, and adapted it to multi-vector visual document retrieval.

This work was done for Professor Dinh Viet Sang's course, class 171133. Our team is Hoang Danh Thai, Nguyen Huu Tuan Tu, Ho Viet Quang, Pham Hien Mai, Doan Trong Hoa and Le Huy Dung.

*[Transition]* Let's start with a simple example of where current retrievers go wrong.

#### Insights

- **One-sentence summary.** The backbone stays frozen. We train only a small lens network of about 3.6 million parameters, and it raises nDCG@10 on every backbone we tested on ViDoRe v3. *(Source: slide 8; parameter count printed in the training log.)*
- **Small model, small cost.** 3.6 million parameters is about 1.4% of ColSmol-256M and roughly 0.1% of a 3-billion-parameter backbone such as ColQwen2.5 or ColPali.

---

## Slide 2: Motivation (≈ 1:00)

Suppose a user asks: **"What was ACME's revenue in 2023?"**

The document collection has three pages that look almost the same:

- the **relevant page**: ACME, 2023, revenue, 12 million dollars;
- a page with the **wrong year**: ACME, 2022, revenue, 10 million dollars;
- a page with the **wrong metric**: ACME, 2023, expenses, 8 million dollars.

A retriever can fail in two ways here.

1. **A detail gets lost.** The three pages share the same layout. In fixed page vectors, that shared layout can overshadow the one detail that matters: the year.
2. **A false match scores highly.** The expenses page matches "ACME" and "2023" very well. Only the metric is wrong, yet it can still score close to the right page.

So the question is: can we make the retriever look at a page *differently depending on what the user is asking*?

#### Insights

- **This is a common pattern, not a toy case.** Business and technical reports repeat the same table layout across years, segments or products. In that case the pages differ in one number or one label. A retriever that encodes each page once, without knowing the question, cannot know which of these details will matter later.
- **Same-document confusions are frequent.** In our earlier error analysis on ViDoRe v3, roughly 3 in 10 of MaxSim's wrong top-1 pages came from the same document as the correct page. These "sibling" pages are exactly the kind of near-duplicate shown here. *(Source: project error analysis of MaxSim on ViDoRe v3.)*
- **The two failure modes map to the two motivations.** "A detail gets lost" motivates TM1 (discrimination). "A false match scores highly" motivates TM2 (noise suppression). Slide 4 states them formally.

---

## Slide 3: Late Interaction with MaxSim (≈ 1:00)

First, a quick reminder of how multi-vector retrievers such as ColBERT and ColPali score a page.

The query is split into tokens, and the page image is split into patches. Each token and each patch has its own vector. In the table, the rows are the query tokens "Revenue," "ACME" and "2023," and the columns are four patches, d1 to d4. Each cell is a cosine similarity. These numbers are illustrative.

The rule is: **one match per token.** Each query token picks the patch with the highest similarity, shown in teal. MaxSim then averages these row maxima. Here that is (0.9 + 0.8 + 0.7) / 3 = 0.8. *[Point to the formula]*

This is simple and works well, but it has a weakness. Because of the max, **a single irrelevant patch can inflate the score of a wrong page.** A token only needs one good-looking patch somewhere on the page, even if that patch belongs to the wrong context.

#### Insights

- **MaxSim has no penalty for irrelevant content.** A page is never punished for patches that match nothing. It is only rewarded for its best match per token. A dense page with many patches therefore has more chances to contain one patch that matches each token well.
- **Every query token gets an equal vote.** The final score is a plain average over tokens, so "ACME" counts as much as "2023". MaxSim has no way to know that, for this question, the year is the deciding token.
- **Technical detail, if asked.** ColQwen2.5 encodes a page into up to 768 patch vectors. Its queries also include a "Query:" prefix and 10 augmentation tokens, and these tokens also take part in MaxSim.

---

## Slide 4: Research Questions and Theoretical Motivations (≈ 1:00)

That leads to our two research questions.

- **RQ1:** How does **QMVU** compare with MaxSim? QMVU adapts *both* the query tokens and the page patches.
- **RQ2:** Where does QuARI-style adaptation improve most over MaxSim? We study this with our multi-vector versions of QuARI.

We also had two theoretical motivations, which we call TM1 and TM2.

- **TM1, discrimination.** A transformation built for this specific query might amplify the detail that sets the right page apart, such as the year.
- **TM2, noise suppression.** The same transformation might weaken misleading features, so MaxSim is less likely to pick an irrelevant patch, for example a logo.

We will come back to TM1 and TM2 when we look at the results.

#### Insights

- **Each motivation makes a testable prediction.**
  - TM1 predicts that gains concentrate on questions where pages differ in a small detail, such as numbers and tables. We test this with the query groups on slides 9 and 11.
  - TM2 predicts that wrong pages which keep reappearing near the top should be pushed down. We test this directly on slide 12 by tracking the same wrong pages before and after reranking.
- **The two research questions separate two design choices.** RQ1 asks whether QuARI's full recipe (update the query and transform the pages) helps. RQ2, together with the QT variant, asks which part of the gain comes from transforming the pages alone.

---

## Slide 5: QMVU and QT Architectures (≈ 1:15)

Here are the two architectures we compare. *[Follow the diagram from left to right]*

We start from the original query tokens and the candidate page patches. A small **hypernetwork** reads the query and generates a matrix **T_q**, a linear map built for this one query. T_q is applied to every page patch, and each transformed patch is normalized. Then MaxSim produces the new page ranking.

The two models differ only in which query tokens go into MaxSim.

- **QMVU updates the tokens.** It is our direct multi-vector adaptation of QuARI. The hypernetwork outputs both T_q and an updated version of every query token. QMVU also serves as the control for QT.
- **QT keeps the tokens fixed.** The hypernetwork still reads the query and still transforms the page patches with T_q, but MaxSim uses the original query tokens.

So QT asks: what can we gain by changing *only how we look at the page*?

#### Insights

- **One lens per query, not per token.** T_q is a single 128 × 128 matrix shared by all tokens of the query and applied to all patches of all candidate pages. It is built as U Vᵀ with rank up to 128, so it can stretch, shrink or rotate any direction of the embedding space.
- **QT is a strict subset of QMVU.** Both use the same hypernetwork. QT simply does not use the query-update output. Any gap between them is therefore due to the query update, not to model size.
- **Why normalization matters.** Without normalizing T_q d_j, transforming the pages would be mathematically equivalent to changing the query (see backup slide 18). Normalization is what makes QT a genuinely different scoring function from MaxSim.

---

## Slide 6: Training the Reranker (≈ 1:00)

Training details.

- **The backbone stays frozen.** We never fine-tune ColQwen2.5, ColPali or ColSmol. We only train the hypernetwork.
- **Both models start exactly at MaxSim.** At initialization, T_q is the identity and the query tokens are unchanged, so the first scores equal MaxSim. Everything the model changes comes from training.
- The hypernetwork is a **four-layer transformer** that refines the page transformation over **four iterations**.
- Both runs use **seed 0**, **5,000 AdamW steps**, and a **symmetric contrastive loss** with temperature **τ = 0.07**.

Each training query is compared against **41 pages** (before duplicates are masked): the **32** relevant pages of the queries in the batch, **7 hard negatives**, and **2 similar pages** that get soft targets instead of being treated as plain negatives.

#### Insights

- **"Start at MaxSim" is a safety property.** At step 0 the lens is the identity and the scores equal MaxSim exactly. Training can only move away from the baseline if the validation signal supports it, and checkpoint selection never picks the untrained step.
- **The temperature choice was decisive.** In earlier runs at τ = 0.02, QMVU moved its query tokens far from the originals (on ColQwen2.5 the cosine between updated and original tokens was about 0.46) and lost 3.25 nDCG@10 points against MaxSim on the full benchmark. At τ = 0.07, the value used in the QuARI paper, the query drift almost disappeared and QMVU recovered 2.96, 1.11 and 1.09 points on ColQwen2.5, ColPali and ColSmol. *(Source: project ablation over τ, full ViDoRe v3 benchmark.)*
- **The negatives are designed for TM1.** Up to 3 of the 7 hard negatives are other pages of the same document, so the loss explicitly trains the lens to separate near-duplicate pages. The 2 similar pages get soft targets so that truly near-identical pages are not punished as hard errors.

---

## Slide 7: Evaluation on ViDoRe v3 and MMDocIR (≈ 1:00)

We evaluate on two benchmarks, and they work differently.

**ViDoRe v3** has 19,252 pages across 8 corpora. For each query, MaxSim first retrieves 100 pages from the whole corpus, and each reranker scores that same list of 100. Our evaluation set, "Full," covers all queries in our project set, about 12,500 queries. We selected these queries using QT gains, which can favour QT, so please keep that in mind when reading the ViDoRe numbers.

**MMDocIR** has 20,395 pages across 313 documents. Each question comes with its source document, and MaxSim and QT rank every page in that document. Here "Full" covers all 1,658 test questions. We measure ranking quality with nDCG@10, and how many relevant pages appear near the top with recall.

#### Insights

- **Reranking has a ceiling.** On ViDoRe v3, QT can only reorder MaxSim's top 100. A relevant page that MaxSim ranks below 100 cannot be recovered, so all reported gains come from better ordering, not from finding new pages.
- **MMDocIR is a harder ranking problem per document but a smaller search space.** Documents have about 65 pages on average (20,395 / 313), up to 844 pages. Each question has 1.27 relevant pages on average, so recall@1 and Hit@1 differ slightly.
- **Confidence intervals respect dependence.** ViDoRe v3 asks the same question in 6 languages, so we resample clusters of translations instead of single queries. On MMDocIR we resample whole documents, because questions about the same document share the same candidate pages.

---

## Slide 8: ViDoRe v3 Results on Full Queries (≈ 1:00)

The main ViDoRe v3 result: **QMVU and QT both improve on MaxSim on all three backbones.**

For nDCG@10:

- **ColQwen2.5:** 53.66 for MaxSim, 54.11 for QMVU and 54.50 for QT.
- **ColPali:** 42.34, 42.69 and 43.00.
- **ColSmol:** 26.40, 27.05 and 27.68.

Hit@1 shows the same pattern. For example, on ColSmol it goes from 23.13 with MaxSim to 23.89 with QMVU and 25.28 with QT.

Two observations. First, **QT is ahead of QMVU on every backbone**, so keeping the query fixed and only adapting the page view works better here. Second, the **smallest backbone, ColSmol, gains the most**. For each run we report the checkpoint with the highest validation nDCG@10, at τ = 0.07.

#### Insights

- **QT roughly doubles QMVU's gain on every backbone.** QT gains 0.84 / 0.66 / 1.28 nDCG@10 points and QMVU gains 0.45 / 0.35 / 0.65. The ratio is 1.87, 1.89 and 1.97. *(Computed from the slide.)*
- **The QT − QMVU gap is statistically clear.** On ColPali and ColSmol, per-query bootstrap gives QT − QMVU = +0.31 [+0.20, +0.43] and +0.63 [+0.51, +0.75] nDCG@10. For Hit@1 it is +0.43 [+0.11, +0.74] and +1.38 [+1.05, +1.71]. *(Source: per-query scores, cluster bootstrap, 2,000 resamples.)*
- **Gains are larger at the top of the ranking.** In all six model–method pairs, the Hit@1 gain is larger than the nDCG@10 gain. For QT: +1.60 vs +0.84, +1.50 vs +0.66, +2.15 vs +1.28. The lens mainly helps by putting the right page first.
- **The weakest backbone benefits most.** ColSmol gains 4.85% relative nDCG@10 and 9.3% relative Hit@1 with QT, compared with about 1.6% relative nDCG@10 for the two larger backbones. A small lens can compensate more when the frozen embeddings are weaker.
- **Most queries are unchanged.** Between QT and QMVU, the top-1 page is identical for about 97% of queries on ColPali and ColSmol. The average differences come from a minority of queries where the ranking actually changes.

---

## Slide 9: ViDoRe v3 Gains over MaxSim by Query Group (≈ 1:15)

Now RQ2: where do the gains come from? We split the queries into three groups: **numbers and tables**, **non-textual evidence** such as charts and images, and **neither**. Each cell shows QMVU / QT gains over MaxSim in points. The first two groups overlap: 1,234 queries are in both.

- On **numbers and tables**, QT gains between +1.00 and +1.74 nDCG@10.
- On **non-textual evidence**, QT gains between +1.01 and +2.09.
- On **neither group**, the gains are much smaller: +0.40 to +0.84 for QT, and QMVU is close to zero or slightly negative on two backbones.

Hit@1 tells the same story: on the first two groups, QT gains between +1.66 and +2.61 points.

How does this connect to our motivations?

- **TM1:** a query-specific map may highlight the year or value that separates otherwise similar tables.
- **TM2:** both models may reduce false matches on features that charts share, such as axes.

#### Insights

- **About two-thirds of the gain comes from under half of the queries.** The two groups cover 5,868 of 12,498 queries (47%), but contribute roughly 64–68% of QT's total nDCG@10 gain. *(Computed from group sizes 4,327 / 2,775 / 6,630 and the slide's gains.)*
- **QMVU's gain is almost entirely inside the two groups.** On "neither" queries, QMVU is at −0.02, −0.12 and +0.19, while QT still gains +0.57, +0.40 and +0.84. Updating the query helps on specific queries but adds nothing, or costs a little, on ordinary ones.
- **QT's advantage over QMVU is largest on ordinary queries.** On the "neither" group, QT − QMVU is +0.51 [+0.36, +0.67] on ColPali and +0.65 [+0.48, +0.82] on ColSmol. On numbers-and-tables for ColPali it is only +0.06 [−0.14, +0.25]. A plausible reading: for numeric and visual queries both designs find the useful signal, while on generic queries the query update drifts and fixing the query is safer. This is an interpretation, not a tested mechanism.
- **On ColPali, the gains are largest where MaxSim is weakest.** ColPali's MaxSim scores 39.10 on numbers-and-tables queries versus 43.64 on the rest. QT gains +1.00 there versus +0.40 on the rest. This fits TM1: the lens helps most where fixed embeddings struggle to separate details.

---

## Slide 10: MMDocIR Results on the Full Test Set (≈ 1:00)

On MMDocIR we compare MaxSim and QT on all 1,658 test questions.

- **ColQwen2.5:** micro nDCG@10 rises from 78.90 to 79.48, **+0.58**.
- **ColPali:** essentially unchanged, 74.39 to 74.33, **−0.06**.
- **ColSmol:** 76.07 to 76.64, **+0.57**.

The right side shows the change in macro recall. On ColQwen2.5 and ColSmol, the largest gain is at **recall@1**: +1.57 and +1.60. At @3 and @5 the changes are mixed, and ColPali drops slightly at @1. So where QT helps, it mainly helps by moving the right page into first place.

A note on method: we used validation nDCG@10 to choose checkpoints, and test nDCG@10 to choose the seed for each backbone.

#### Insights

- **The backbone gap almost disappears on MMDocIR.** On ViDoRe v3 ColQwen2.5 leads ColSmol by 27 points (53.66 vs 26.40). On MMDocIR the gap is only 2.8 points (78.90 vs 76.07), and ColSmol even beats ColPali. One reason: MMDocIR questions are English-only, while ViDoRe v3 averages 6 languages. In our baseline run, ColSmol scored 55.6 nDCG@10 on English ViDoRe queries but 27.7 across all 6 languages, so its low ViDoRe score is mostly a multilingual weakness.
- **QT sharpens the top rather than the whole list.** On ColQwen2.5 and ColSmol, recall@1 rises by about 1.6 points while recall@5 drops by about 0.4–0.5. The lens moves the right page to rank 1, sometimes at the cost of a second relevant page lower down.
- **The direction holds across seeds.** Averaging per-question scores over all four training seeds, the gain is +0.27 on ColQwen2.5 (3 of 4 seeds positive) and +0.27 on ColSmol (4 of 4 seeds positive). ColPali is −0.20 (0 of 4). *(Source: MMDocIR training runs, best checkpoint per seed.)*
- **In-domain training helps.** The QT lens here was trained on MMDocIR's own training data (about 30,000 questions from 7 sources, with test-like documents blocked by an image near-duplicate check). Compared with the lens trained on our ViDoRe-side data, it scores +0.61 nDCG@10 higher on ColSmol, CI [+0.14, +1.14].
- **Reference point to the MMDocIR paper.** ColSmol-256M with QT reaches 58.5 macro recall@1. The paper reports 57.0 for Col-Phi3, a retriever trained on MMDocIR. The models and versions differ, so this is only a rough reference.

---

## Slide 11: MMDocIR Gains by Question Group (≈ 1:00)

Again we ask where the gains come from. *[Point to the table]*

- **Table evidence**, 314 questions: +1.66 on ColQwen2.5, +0.30 on ColPali and +1.42 on ColSmol. This is the largest gain.
- **Recurring noisy pages**, 405 questions: +0.67, +0.16 and +0.54. These are questions where a wrong page keeps showing up near the top. We define them precisely on the next slide.
- Together these two groups, 719 questions, gain +1.10, +0.22 and +0.92.
- **Other** questions, 939, change little: +0.18, −0.27 and +0.29.

Linking back:

- **TM1:** table questions show the largest gains. QT may help pick out the right cell among similar entries.
- **TM2:** gains on recurring noisy pages fit the idea that QT can weaken false matches.

#### Insights

- **43% of questions carry most of the gain.** The table and recurring-noise groups hold 719 of 1,658 questions, but contribute about 82% of the overall gain on ColQwen2.5 and 71% on ColSmol. *(Computed from the slide: 719 × group gain vs 939 × "Other" gain.)*
- **Inside the recurring-noise group, tables again matter.** For recurring-noise questions that also involve a table, QT gains +1.33 on ColPali and +1.96 on ColSmol. Without a table it changes −0.43 and −0.18. ColQwen2.5 is the exception (+0.49 with a table, +0.76 without).
- **Table-heavy domains improve.** Averaged over four seeds, Laws (+1.72 / +3.13 / +0.24) and Financial reports (+1.28 / +0.05 / +0.30) improve on all three backbones.
- **Tables transfer across datasets; charts do not.** Numeric and table questions gain on both ViDoRe v3 and MMDocIR. Chart and figure questions gain on ViDoRe v3 but slightly decline on MMDocIR (four-seed average −0.25 / −0.83 / −0.12). This is an open question worth naming honestly if asked.

---

## Slide 12: MMDocIR Results for Recurring Noisy Pages (≈ 1:15)

Let's look at those noisy pages more closely.

**Definition:** a question is in this group if at least two backbones place the *same wrong page* in their top three, both for this question and for at least two other questions in the same document. That gives **405 questions** and **155 distinct noisy pages**.

We then track the same **523 question–page pairs** from MaxSim to QT. On every backbone, **more noisy pages fell than rose**:

- ColQwen2.5: 73 fell, 52 rose;
- ColPali: 66 fell, 62 rose;
- ColSmol: 117 fell, 80 rose.

More of them also **left the top three than entered it**: 23 versus 10, 25 versus 8, and 54 versus 16.

But we also asked a stricter question: **do noisy pages fall more often than other wrong pages that start at the same rank?** That was true in only **4 out of 9** comparisons. So, to be fair to the data, **the evidence for TM2 is limited.** QT does push these pages down, but not clearly more than other wrong pages.

#### Insights

- **QT pushes noisy pages down more than up.** The ratio of pages that fell to pages that rose is 1.40, 1.06 and 1.46. The ratio of pages leaving the top 3 to pages entering it is 2.3, 3.1 and 3.4. Net, 13, 17 and 38 noisy pages leave the top 3.
- **ColSmol's lens changes the most.** 38% of the 523 pairs change rank on ColSmol (197 pairs), versus about 24% on the two larger backbones. This matches slide 8: the weakest backbone is the one the lens reshapes most.
- **Why 4 of 9 is the key number.** Pages already near the top tend to fall after any reranking, simply because there is little room to rise. Comparing with other wrong pages at the same starting rank removes this effect. After that correction the result is close to a coin flip (4 of 9), so QT does not appear to target recurring pages specifically.
- **The group result is robust to how we select it.**
  - Selecting questions using only the other two backbones (so a model is never selected by its own errors) still gives +0.72, +0.46 and +0.63.
  - One long news document supplies 97 of the 405 questions. Removing it still gives +0.69, +0.62 and +0.74.
  - Across 15 threshold settings (top-k and minimum number of other questions), the gain stays non-negative on ColQwen2.5 and positive on ColSmol. ColPali is mixed.
- **A real example (question 424).** The noisy page drops from rank 1 to 3 on ColSmol, while the correct page rises from rank 14 to rank 1.

---

## Slide 13: User Interface (≈ 0:45)

We also built a small demo application.

- **Document library:** users can upload PDFs or images. The demo collection has 24 pages from two sustainability reports.
- **Asking a question:** the user selects a collection and types a question. ColQwen2.5 retrieves the candidate pages, and QT reranks them.

*[If live demo: open the app and select the collection now]*

#### Insights

- **Two-stage design keeps the app cheap.** MaxSim scores the whole collection once and keeps 100 pages. The lens then needs one forward pass of the small hypernetwork per question and a 128 × 128 matrix product per patch of those 100 pages. The lens for a question is only 16,384 numbers, so it can be cached for repeated questions.
- **A built-in correctness check.** Loading the untrained checkpoint (T = I) must reproduce MaxSim's order exactly. We use this to confirm that the app scores pages the same way as the evaluation code before trusting any rank change.
- **The index is the main storage cost.** From our encoding runs, ColQwen2.5 needs about 0.18–0.19 MB per page in fp16, so 10,000 pages need about 2 GB. This is an estimate derived from measured sizes, not a benchmark of the app.

---

## Slide 14: Checking an Answer Against the Source (≈ 1:00)

Here is an example query: *"How much did McDonald's reduce virgin fossil fuel-based plastic in Happy Meal toys by the end of 2023 compared to 2018?"*

- **Generated answer:** Qwen2.5-VL reads the top pages and reports a **63.7% drop** from 2018 to 2023.
- **Check the evidence:** the user does not have to trust the answer blindly. Clicking the first result opens **page 21 of McDonald's report**, where the number can be verified.
- In the ranking, QT moves **page 17 of the RBI report** from fourth to third.

The point of this slide is that retrieval comes first: if the right page is not near the top, the answer model has nothing reliable to read.

#### Insights

- **Reranking matters beyond rank 1.** Here the top page does not change, but QT moves a relevant passage from the second report up into the top 3. In a retrieval-augmented answer, the top few pages are what the generator reads, so rank 3 versus rank 4 can decide whether that evidence is used.
- **Every answer is traceable.** The answer is linked to the exact source page, so a user can verify "63.7%" against page 21 instead of trusting the generator.
- **The demo is an illustration, not a measurement.** All performance claims come from the benchmark results on slides 8–12.

---

## Slide 15: Discussion (≈ 1:00)

Back to our two motivations.

- **Distinguishing details, TM1.** On ViDoRe v3, QT gains are larger for numeric, tabular and non-textual queries. On MMDocIR, questions with table evidence show the clearest gains. Both fit the idea that a query-specific transformation helps separate pages that differ in one detail.
- **Noise suppression, TM2.** On MMDocIR, repeated distractors left the top three more often than they entered it. However, as we saw, they did not fall clearly more often than other wrong pages at the same rank.

**Future work:** a controlled test of QMVU's query update. Take two tables with the same heading but different years, and hold QMVU's page transformation fixed. Then check whether the query update moves the token "2019" toward "revenue," and whether it narrows the gap between the year token's best-match scores on the two tables. This would tell us directly whether the query update does what TM1 predicts.

#### Insights

- **The table finding replicates under different conditions.** ViDoRe v3 reranks a 100-page shortlist from a large corpus in 6 languages; MMDocIR ranks every page of one English document. The lens was also trained on different data for each benchmark. Table questions improve in both, so the finding is not tied to one protocol.
- **Fixing the query is the better default.** QT beats QMVU on all three ViDoRe backbones, and the advantage is largest on ordinary queries. Updating the query adds risk without a clear benefit in our setting.
- **Why the proposed experiment is clean.** Holding the page transformation fixed isolates the query update. If "2019" moves toward "revenue" and the score gap between the two tables narrows, that is direct evidence for TM1 at the token level, rather than an inference from group averages.

---

## Slide 16: Conclusion (≈ 1:00)

To conclude: **on both datasets, QT improves retrieval for questions about tables.**

- **ViDoRe v3:** on our selected queries, both QMVU and QT beat MaxSim on all three backbones. QT gains more on numeric, tabular and non-textual queries than on the rest.
- **MMDocIR:** in all three selected runs, QT raises mean nDCG@10 for questions with recurring noisy pages, and more of these pages leave the top three than enter.

**What do the results suggest?** The gains on numeric and table-based queries suggest better discrimination, TM1. On all three backbones, more repeated distractors left the top three than entered it, which is consistent with noise suppression, TM2, though that evidence is still limited.

Thank you for listening. We are happy to take your questions.

#### Insights

- **Three take-aways to repeat if time is short.**
  1. A frozen retriever can be improved with a small query-specific lens (about 3.6M parameters).
  2. Transforming only the pages (QT) works better than also changing the query (QMVU), roughly doubling the gain on ViDoRe v3.
  3. The gains concentrate on numeric and table questions on both benchmarks, which supports TM1. The evidence for TM2 is weaker.
- **What we do not claim.** We do not claim that QT suppresses noise at the patch level. The same-rank comparison on slide 12 does not support that strongly.

---

## Backup slides (use only when asked)

### Slide 17: Appendix A. Patch Normalization (1/2)

*Use if asked: "Why do you normalize the transformed patches?"*

A long patch vector can win even when another patch points closer to the query. *[Left diagram]* Before normalization, patch A has the larger dot product just because its vector is longer. *[Right diagram]* After normalization, both patches have the same length, and patch B, which points closer to the query, wins. Normalization makes the score depend on direction, not length.

#### Insights

- **Connection to TM2.** Normalization rewards direction, not length. If the lens shrinks directions that many patches share, such as layout or background, then after normalization the patches that differ in the useful direction stand out. This is an interpretation of how the mechanism could support noise suppression, not a measured effect.

### Slide 18: Appendix A. Patch Normalization (2/2)

*Use if asked: "Isn't transforming the pages the same as transforming the query?"*

Without normalization, it would be. For a unit query token q_i, q_iᵀ T_q d_j equals (T_qᵀ q_i)ᵀ d_j. A single change to the query token reproduces the dot product for every patch, so the page transformation would add nothing.

With normalization, the score is q_iᵀ T_q d_j divided by the norm of T_q d_j. **Each patch has its own denominator**, and dividing by it can change which patch MaxSim selects. That is why QT is not just a query rewrite.

At initialization, T_q is the identity and the queries are unchanged, so both methods start exactly at MaxSim.

#### Insights

- **Each patch is rescaled differently.** Dividing by ‖T_q d_j‖ means patches whose length the lens shrinks get boosted relative to others, and vice versa. That per-patch rescaling is the only thing a pure query change cannot reproduce, and it is why the max in MaxSim can switch to a different patch.
- **Initialization equals MaxSim exactly.** Because the backbone vectors are already unit length, T_q = I gives cos(q_i, d_j) = q_iᵀ d_j, so the first evaluation reproduces the baseline to numerical precision.

### Slide 19: Appendix B. Temperature and Checkpoint Selection

*Use if asked about training settings or checkpoints.*

The only design difference between QMVU and QT is the query update: yes for QMVU, no for QT. Both use loss temperature 0.07, seed 0 and 5,000 training steps, and both start from the identity map. A temperature of 0.05 is used only for the weights of the semi-positive pages.

We select checkpoints by validation nDCG@10. The selected steps for QMVU and QT are 2,999 and 4,999 on ColQwen2.5, 499 and 499 on ColPali, and 499 and 1,499 on ColSmol. On ColQwen2.5, step 4,999 is both the final step and the best QT step.

#### Insights

- **ColPali peaks very early.** Both QMVU and QT select step 499 on ColPali, which is the first validation checkpoint. The same happens on MMDocIR, where all four ColPali seeds select step 499. ColPali's embeddings seem to reach their best adapted state quickly, and validating more often in the first 500 steps could find a slightly better point.
- **ColQwen2.5's QT keeps improving.** Its best checkpoint is the final step, which suggests that longer training might still help. We have not tested this.
- **Semi-positive temperature is separate.** The 0.05 temperature only sets the soft-target weights of similar pages. It is not the loss temperature.

### Slide 20: Appendix C. What Changes When the Query Is Fixed?

*Use if asked: "Why should fixing the query make any difference?"*

In QMVU, apply the same orthogonal matrix R to every updated query token q′_i and every transformed patch T_q d_j. Because RᵀR = I, the cosine does not change: cos(R q′_i, R T_q d_j) = cos(q′_i, T_q d_j). So MaxSim scores, rankings and the loss all stay the same. QMVU has this freedom built in.

This symmetry alone **cannot explain** a ranking gap between QMVU and QT, since it changes no score. What QT does is restrict it: QT requires R q_i = q_i for every original token. QT can still act freely on the orthogonal complement of the span of the query tokens. So fixing the query removes one kind of freedom. The symmetry is proved, but why QT ends up ahead of QMVU is still an open question.

#### Insights

- **QMVU has a lot of redundant freedom.** The group of 128 × 128 orthogonal matrices has 128 × 127 / 2 = 8,128 independent directions. Any of these rotations, applied jointly to updated tokens and transformed patches, leaves the loss unchanged, so QMVU's solution is not unique.
- **QT removes part of this freedom.** Requiring R q_i = q_i for every query token fixes R on the span of the query tokens. Only rotations of the remaining directions are still free.
- **What this does and does not explain.** The symmetry proves that QMVU and QT can represent rankings in redundant ways. It does not prove that this redundancy causes the gap between them. A plausible hypothesis is that the extra freedom makes QMVU harder to optimize, but we have not tested it.

### Slide 21: Selected References

*No need to read aloud. If asked about sources:* QuARI by Xing et al. (NeurIPS 2025) is the method we adapted. ColBERT introduced late interaction with MaxSim. ColPali applied it to page images. ViDoRe V3 is the benchmark we evaluate on.

#### Insights

- **How our adaptation differs from QuARI**, if asked:
  - QuARI was designed for single-vector models (CLIP/SigLIP); we apply the lens inside multi-vector MaxSim.
  - We use rank 128 instead of 64 and start from the identity map so training begins at the baseline.
  - We also test QT, which QuARI does not have: it keeps the query fixed and transforms only the pages.

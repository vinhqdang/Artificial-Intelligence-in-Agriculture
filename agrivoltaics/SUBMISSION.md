# Submission record

- Journal: Artificial Intelligence in Agriculture (Elsevier)
- Title: Light-sharing control for tracker-based agrivoltaics under a yield floor: a simulation study of what learning adds and what shade-response uncertainty costs
- Author: Quang-Vinh Dang, British University Vietnam (ORCID 0000-0002-3877-8024)
- Submitted: 2026-10-19
- Repository state at submission: commit `ad074c9` on `main`

## Files submitted
- Manuscript: `agrivoltaics/pdf/Dang_light-sharing-control-tracker-agrivoltaics_AIA-submission.pdf` (56 pages; source `manuscript/main.tex`)
- Highlights: `agrivoltaics/pdf/Dang_light-sharing-control-tracker-agrivoltaics_highlights.pdf`
- Supplementary material: `agrivoltaics/pdf/Dang_light-sharing-control-tracker-agrivoltaics_supplementary-material.pdf` (8 pages; source `manuscript/supplement.tex`)
- Title, abstract, keywords (plain text): `agrivoltaics/pdf/Dang_light-sharing-control-tracker-agrivoltaics_title-abstract-keywords.txt`

Build: `manuscript/build.sh` compiles the supplement and the main text together (they cross-reference each other).

## Open items
- Deposit the code and results archive (for example on Zenodo) and add the DOI to the data and code availability statement; the text currently says the archive will be deposited at acceptance.
- State the page count (56 plus 8 of supplement) in the cover letter.
- Outstanding minor points from the last internal review round: note in the Table cost caption that the economic analysis uses training seed 0; state the direction of the omitted costs on the net value of agrivoltaics.
- The two non-open-access papers (Marrou et al. 2013, Valle et al. 2017) are noted in `literature/README.md` and are not redistributed.

## Outcome
- Manuscript reference: AIA-D-26-01992.
- Editorial decision, reported 2026-11-04: the manuscript did not pass the initial quality check of the editors and was not sent to external reviewers (desk rejection). No reasons were given in the notice.
- Next step: choose another journal and reformat; the current text, figures and supplement are in this folder.

## Second submission: Agricultural Systems (in preparation)
Changes made for the journal's guide for authors (recommended maximum 8000 words; structured abstract of at most 250 words; 1 to 7 keywords; 3 to 5 highlights of at most 85 characters; graphical abstract required; Option C research-data policy):
- Main text reduced to about 5700 words in 24 to 25 pages (from 56 pages); full methods and results moved to the supplementary material (about 48 pages).
- New section on learning the design margin: conformal calibration and a learned design network (scripts \`src/analysis_conformal.py\`, \`src/learned_design.py\`, \`src/fig_design_learning.py\`).
- Structured abstract (240 words), 7 keywords, 5 highlights (71 to 79 characters), graphical abstract (13 cm x 6.5 cm, 300 dpi).
- Files for upload are in \`agrivoltaics/pdf/\`; sources in \`manuscript/\` (\`build.sh\` compiles the supplement and the main text together).

Open items before submitting:
- Research data: deposit the code and results in a repository (for example Zenodo) and cite the DOI; the journal requires deposit or a statement of why not.
- Declaration of generative AI use: the journal requires a statement before the reference list when such tools were used in preparing the manuscript; decide on the wording (Elsevier policy).
- Read the editorial directions linked from the journal's aims and scope; check the fit once more (whole-farm or landscape-level systems focus).
- The numbers in the design section come from a re-run of the pipeline after the computing environment was rebuilt (weather re-downloaded, caches rebuilt); at pair level they agree with the older design tables of the supplement (70% and LER 1.493 for the mean-response design). The controller and economic results are still those of the original run.
- Round-9 review fixes: pair-level analysis of the design section without overlap between calibration and test pairs, per-crop conformal calibration dropped, learned design compared with the margin frontier with bootstrap intervals, text qualified (single-axis trackers, strict 90% floor, maize).
- Cover letter; suggested reviewers if wanted.
- Compile with the fonts and class used here; check the PDF once more for tables and figure legibility at journal size.

## Second submission: Agricultural Systems — submitted
- Submitted: November 2026 (date of the submission-system confirmation to be added).
- Repository state at submission: commit `f2b9c90` on `main`.
- Files submitted (all in `agrivoltaics/submission_AgriculturalSystems/`): cover letter, abstract, manuscript (LaTeX source zip and PDF, 25 pages), highlights, graphical abstract, supplementary material (49 pages). Declaration of competing interests was completed in the submission system.
- Manuscript reference number: to be added when the confirmation e-mail arrives.
- Still open: the generative-AI declaration (decide and, if applicable, add), the deposit of code and results in a repository with a DOI (the cover letter and data statement say it will be cited before publication), and the date and reference number above.
- Keep the build reproducible: `manuscript/build.sh` compiles the supplement and the main text together; the submission package was compiled standalone from the zip.

## Outcome of the Agricultural Systems submission
- Manuscript reference: AGSY-D-26-04991.
- Editorial decision, reported 2026-11-08: rejected without review because the manuscript does not fit the scope of the journal; the Editor-in-Chief suggested a more agricultural-technology oriented journal.
- Both submissions so far (Artificial Intelligence in Agriculture, AIA-D-26-01992; Agricultural Systems, AGSY-D-26-04991) were returned at the initial editorial check, the first without reasons.
- Next step: choose a journal closer to agricultural technology, engineering or energy and reformat; the compact text, supplement, figures, graphical abstract and cover-letter template are in `agrivoltaics/submission_AgriculturalSystems/` and `agrivoltaics/pdf/`.

## Third submission: Computers and Electronics in Agriculture (package ready)
- Reformatted for the journal's guide for authors: unstructured abstract of 241 words (limit 250), 7 keywords, 5 highlights of 74 to 81 characters (limit 85), graphical abstract, numbered sections, LaTeX source, Option C data statement.
- New title: "Differentiable simulation for agrivoltaic tracker control under a yield floor: what learning adds and what shade-response uncertainty costs". The text is reframed around the investigator-developed tools (differentiable simulator, gradient-trained controller, conformal design); economics, global potential and warming are one short subsection, details in the supplement. The text states that the evaluation is by simulation on public data.
- Files for upload: `agrivoltaics/submission_ComputersElectronicsAgriculture/` (cover letter, abstract, highlights, graphical abstract, LaTeX source zip, manuscript PDF 23 pages, supplement PDF 49 pages, title/abstract/keywords text).
- Fit risk: the journal treats prototyping on public data without the authors' own experiments as preliminary; a scope return is possible. Fallbacks: Smart Agricultural Technology, Biosystems Engineering.
- Open items: generative-AI declaration (decide and add if applicable), deposit of code and results with a DOI (the data statement says it will be cited before publication), cover-letter date, submission date and reference number once known.

## Third submission: Computers and Electronics in Agriculture — submitted
- Submitted: November 2026 (date of the submission-system confirmation to be added).
- Repository state at submission: commit `289a23c` on `main`.
- Files submitted (all in `agrivoltaics/submission_ComputersElectronicsAgriculture/`): cover letter, abstract, highlights, graphical abstract, manuscript (LaTeX source zip and PDF, 23 pages), supplementary material (49 pages). Declaration of competing interests was completed in the submission system.
- Manuscript reference number: to be added when the confirmation e-mail arrives.
- Still open: the generative-AI declaration (decide and, if applicable, add), the deposit of code and results with a DOI (the data statement says it will be cited before publication), and the date and reference number above.
- If returned for scope again: Smart Agricultural Technology or Biosystems Engineering.

## Outcome of the Computers and Electronics in Agriculture submission
- Manuscript reference: COMPAG-D-26-11872.
- Editorial decision, reported 2026-12-26: rejected after initial evaluation, without external review, as not appropriate for the journal's readership. No specific comments were given (the reviewer section of the notice is empty).
- The notice carries the earlier title ("Light-sharing control for tracker-based agrivoltaics under a yield floor: ..."), not the title of the package prepared for this journal; check in Editorial Manager which title and files were actually submitted.
- Transfer offer: Agricultural Systems, which already returned the manuscript for scope (AGSY-D-26-04991). The notice also mentions Smart Agricultural Technology in its text, but does not list it as a transfer target.
- The notice advises reducing text similarity and checking the English before a transfer; no similarity figure was given.
- All three submissions so far (AIA-D-26-01992, AGSY-D-26-04991, COMPAG-D-26-11872) were returned without external review.

## Fourth submission: Smart Agricultural Technology — submitted
- Submitted: 2026-12-26 (date on which the submission was reported; date of the system confirmation to be added).
- Manuscript number: to be added.
- Title: "When does learning improve agrivoltaic tracker control? A comparison with optimised crop-specific schedules under yield constraints".
- Version prepared for submission: commit `128db06`.
- Article type: regular article recommended, none of the special issues offered (Smart Irrigation, Spectral Imaging & AI, Targeted Crop Protection) fits; the type selected in the system is to be confirmed.
- Status: waiting for the editor's first decision.
- Package: `agrivoltaics/submission_SmartAgriculturalTechnology/` (cover letter, abstract, highlights, graphical abstract, LaTeX source zip, manuscript PDF 40 pages, supplement PDF 39 pages, separate figure files, title/abstract/keywords text).
- Format per the guide for authors: abstract within 250 words, 7 keywords, 5 highlights of at most 85 characters, numbered references with abbreviated journal names, single anonymised review, research data Option B. The journal is open access and charges an article publishing charge.
- Field trials: the simulator is tested, without refitting, against 20 yield comparisons from four published trials under solar trackers. It underestimates yield retention by 0.09 on average (RMSE 0.15 against 0.14 for proportional loss).
- Major revision after a pre-submission reviewer report (Major Revision). All tables were computed again under one protocol (`src/pooled.py`, `src/components.py`, `run_revision_eval.sh`; tables by `src/make_tables.py`):
  - Unit of analysis: 222 distinct held-out crop-site pairs, averaged over splits and training seeds; intervals from a bootstrap of 10-degree blocks; equivalence tests.
  - Density step 0.005 instead of 0.05, density chosen from 2001-2014 and judged on 2015-2019; comparisons repeated for four climates and other settings.
  - Baselines added: seasonal sharing that stops at maturity, a light-budget rule and a crop-specific window (two dates per crop). The crop-specific window was added after the results by crop were known; the manuscript says so.
  - Main result: the neural controller (LER 1.311) beats one schedule for all crops (1.302) by 0.009 and is equivalent to the crop-specific window (1.311). The ranking was repeated under 32 shade responses.
  - Design margins and the design network are calibrated only on seasons up to 2014.
  - Dropped from the paper: feedback controllers, controllers conditioned on the floor, chance-constrained training, ensemble E1.
- Second revision after a further pre-submission report (Major Revision):
  - New title: "When does learning improve agrivoltaic tracker control? A comparison with optimised crop-specific schedules under yield constraints". The packages of the earlier submissions keep the old title.
  - Maize trial: the two module layouts are separate treatments and the actual planting and harvest dates are used (wheat too); the conclusions of the validation did not change.
  - Replication on the seasons 2020-2024 with controllers and densities frozen. The protocol (`REPLICATION_PROTOCOL_2020_2024.md`) was committed before the seasons were simulated. All its predictions held.
  - Ranking under 32 shade responses reported for three cases: density designed again, density of the main analysis kept, one array for both controllers.
  - Added: light-budget rule with memory, severity of the misses, paired cost comparison, crop-specific window in all sensitivity runs and in the simulations at the trial sites, predictions from the mean of the response curves.
  - The claim that there is no practical reason to prefer the network was removed: its net value is higher under the assumed costs.
- Third revision after a further pre-submission report (Minor Revision):
  - Equivalence of the neural controller and the crop-specific window under 32 responses reported for margins of 0.0025, 0.005, 0.01 and 0.02 and five ways of setting the density.
  - Trade-off on one array (electricity, retention, seasons and pairs that change sides) for 2015-2019, 2020-2024 and all 32 responses.
  - Field trials: error with whole locations left out (0.120); the statement on the 7.7% maize loss was removed from the supplement.
  - Design rules repeated with the crop-specific window; severity of the misses and distribution of retention also for 2020-2024; differences by crop moved to the main text.
  - Sensitivity to the rotation rate of the tracker (60 and 30 degrees per hour).
  - Wording: historical mean-retention constraint instead of strict floor; margin and conditions of the economic difference in the abstract.
- Authors: Quang-Vinh Dang (British University Vietnam; submitting author; ORCID 0000-0002-3877-8024), Dat Le (Ho Chi Minh City University of Economics and Finance; corresponding author; ORCID 0009-0005-5038-8570), Minh Ngoc Dinh (Millennia Education; ORCID 0000-0003-4026-6068).
- Items open when the package was prepared (outcome not recorded here unless marked DONE):
  - CRediT roles of Dat Le and Minh Ngoc Dinh (discussion of ideas, literature review, review of the manuscript): Conceptualization, Investigation, Writing - review & editing; both should confirm them.
  - Confirm with both co-authors: competing interests, funding, the statement on generative AI, approval of the final version.
  - DONE: the maize article (Sanchez et al. 2026) was checked in its preprint (10.2139/ssrn.5039911): yields, planting and harvest dates, hybrid, ground coverage and shading below the contiguous modules agree with the data used. The preprint gives 0-20% for the checkerboard modules where the extraction tables give a mean of 12%; both ends were run and the conclusions do not change. The published version (10.1038/s44264-026-00141-0) has not been read.
  - Declaration of generative AI use: added before the reference list (support for coding and writing). The template of the guide has a field for the name of the tool; no name is given.
  - Full postal address of the affiliation on the title page.
  - Article publishing charge: check the amount and the funding.
  - Text-similarity check; deposit of code and results with a DOI.

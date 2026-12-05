# Revision R1 (JVOICE-D-26-02004): analysis scripts

Scripts added for the revision requested by Reviewer 1. All of them read the
caches produced by the earlier blocks (`svd_cache`: `a2_index.pkl`,
`a2_vowel_all_index.pkl`, eGeMAPS tables and layer-4 embeddings) and
`svd_information.csv`. Each writes an HTML report and CSV tables to
`svd_cache/artigo2_saida`.

| Script | What it computes | Manuscript |
|---|---|---|
| `artigo2_bloco23_revisor.py` | Excluded healthy sessions; recording date as covariate (Table 6); age prediction within groups (Table 10); /a/ at comfortable pitch (Table 4); timing features | Sections 2.3, 2.8, 2.9, 3.1 to 3.5 |
| `artigo2_bloco24_pvqd_v5.py` | Perceptual Voice Qualities Database: age baseline, acoustic representations, matched pairs, CAPE-V severity (Table 11) | Sections 2.10, 3.6 |
| `artigo2_bloco25_metodos.py` | Table 2 (speakers, recordings, age by group and sex) and file check of the healthy sessions | Section 2.2 |
| `artigo2_bloco26_zenodo.py` | Reads the official SVD release on Zenodo (record 16874898) without downloading it whole: reason for the 235 excluded healthy sessions, sentence duration and the duration-controlled contrast | Sections 2.2, 2.9, 3.4 |
| `artigo2_bloco27_fusoes.py` | Combination rows of Table 6 with the combination defined in Section 2.6 (only the self-supervised vector reduced by PCA, eGeMAPS appended after standardization) | Section 3.3 |

Protocol shared by all blocks: speaker-grouped stratified 5-fold
cross-validation repeated with 5 seeds, number of principal components
selected inside the training folds, L2 logistic regression with balanced
class weights, and 95% intervals from 2,000 bootstrap resamples of speakers.

Blocks 25 to 27 import the statistical functions of block 23, so keep the
files in the same folder. Usage, from an Anaconda prompt:

```
python artigo2_bloco23_revisor.py
python artigo2_bloco24_pvqd_v5.py "<folder with the PVQD files>"
python artigo2_bloco25_metodos.py
python artigo2_bloco26_zenodo.py
python artigo2_bloco27_fusoes.py
```

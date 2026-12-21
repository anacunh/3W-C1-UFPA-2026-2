# Supervised classification of undesirable events in offshore wells
Ana Laura Ribeiro da Cunha · UFPA · PPGGF0123 · 2026.2 · C1

## Research question
Do temporal networks outperform tree ensembles on statistical features when validation wells are held out? The primary analysis uses 3W 2.0.0, V5, seed 42 and eight classes. Each window has 100 time steps, a stride of 50 and five sensors.

## Reading the study
Start with the self-contained [individual report](C1_Individual_Report.ipynb) with its saved outputs. It can be run independently in Colab without training or Drive access. The main reserved comparison covers 147,490 windows in eight wells. Macro F1 was 25.22% for soft voting and 14.68% for CNN1D. The 437 represented files out of 438 listed remain a coverage limitation. Notebook 07 reports separate development experiments on a sample of 19,324 windows for the matched comparison.

## Reproduction
1. Download or clone this repository. Place its contents directly in the Google Drive folder `MyDrive/3W_C1_2026_2`. In Colab the corresponding root is `/content/drive/MyDrive/3W_C1_2026_2`.
2. See [data instructions](data/README.md). Use the official 3W release and the original well allocation. Preserve the recorded folds.
3. Use Google Colab and mount Drive. After mounting, run `%pip install -r /content/drive/MyDrive/3W_C1_2026_2/requirements.txt` if required. Dependencies are listed without a full lock. Recorded versions are in the environment JSON files in the documentation. CPU and GPU builds may differ.
4. Run the notebooks in order, from top to bottom. Notebooks 01–02 prepare the data, 03–04 train models, 05 performs paired evaluation, 06 consolidates results and 07 performs complementary analyses. Use a separate working copy to avoid replacing archived results.

1. [3W_C1_01_Data_Analysis](notebooks/3W_C1_01_Data_Analysis.ipynb)
2. [3W_C1_02_Preprocessing](notebooks/3W_C1_02_Preprocessing.ipynb)
3. [3W_C1_03_Machine_Learning](notebooks/3W_C1_03_Machine_Learning.ipynb)
4. [3W_C1_04_Deep_Learning](notebooks/3W_C1_04_Deep_Learning.ipynb)
5. [3W_C1_05_Evaluation_XAI](notebooks/3W_C1_05_Evaluation_XAI.ipynb)
6. [06_Final_Project_Consolidation](notebooks/06_Final_Project_Consolidation.ipynb)
7. [07_Complementary_Experiments_C1](notebooks/07_Complementary_Experiments_C1.ipynb)

## Evidence
See [consolidated tables](final_consolidation/tables/), [figures](final_consolidation/figures/) and [complementary results](results/07_complementary/). The SHA-256 manifest describes the submitted files. Raw measurements, large tensors, model checkpoints and caches must be obtained or regenerated. Consult the report for references, limitations and interpretation.

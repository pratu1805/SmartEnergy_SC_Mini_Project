# Literature Review

**Project:** SmartEnergy - Autoencoder-based household energy anomaly detection (SPIT M.Tech Soft Computing)

**Verification status (please read).** Every paper below was located and read on its publisher / repository page while preparing this document. DOIs were copied from those pages; they could **not** be resolved through Crossref/doi.org from the build environment, so click each DOI link once before submission and correct anything that differs. Summaries are paraphrases of the abstracts/papers, not quotations. Items marked *Reviewer's observation* are our own inference, not claims by the authors. Papers 1-4 use the UCI dataset; 5-8 use other data and are included for method relevance.

All 8 papers below were confirmed to exist by fetching a publisher, PMC, or institutional repository page. Details come from those fetched pages. The fetch tool returned paraphrased abstract summaries, not verbatim abstracts, so the wording below is paraphrase. Items marked "Reviewer's observation" are my own inference from the method, not claims made by the paper.

**Relevance to the UCI dataset:** Papers 1 to 4 use the UCI household power dataset. Papers 5 to 8 are closely related (autoencoder or VAE anomaly detection on household or appliance data, or a survey) but use other datasets. This is stated for each paper.

---

## Papers

### 1. Enhancing anomaly detection in distributed power systems using autoencoder-based federated learning (uses UCI, hourly)
- **Authors:** Kimleang Kea, Youngsun Han, Tae-Kyung Kim
- **Year:** 2023 (published 18 August 2023)
- **Venue:** PLOS ONE, vol. 18, no. 8, article e0290337
- **DOI:** https://doi.org/10.1371/journal.pone.0290337
- **Objective:** Detect anomalies in power consumption data from distributed IoT devices while keeping raw data on each device (proposed method: FLAE).
- **Methodology:** Each of 6 simulated clients trains a local autoencoder (4 hidden encoder layers, mirrored decoder, tanh, window length 15). The server aggregates weights with FedAvg. Data are preprocessed with a Savitzky-Golay filter and min-max scaling. The anomaly score is the autoencoder reconstruction error (L2 norm). The threshold is set automatically with Peak Over Threshold (generalized Pareto fit). The data are the UCI individual household electric power consumption dataset, converted to hourly records covering four years. Anomalies were inserted manually by doubling values.
- **Key findings (as reported):** FLAE reached accuracy 0.9968, precision 0.9906, recall 0.9995, AUC 0.9978 and F1 0.9950. Its F1 was slightly below DAGMM (0.9952) and above the standalone AE (0.9945), USAD (0.9947), MAD-GAN and OmniAnomaly. Non-federated models detected anomalies on only three to four of the six devices, while FLAE was consistent across devices.
- **Limitations (stated by authors):** Training was simulated on one machine, so communication and computation costs on real IoT hardware were not analyzed. Security and threat models were not examined. FLAE sometimes performed below non-federated models (attributed to data quality, device participation and the FL algorithm). FLAE was excluded from the training-size ablation. **Reviewer's observation:** the anomalies are synthetic (values doubled), and the data come from a single household split into simulated clients.

### 2. Deep Learning Neural Network Prediction System Enhanced with Best Window Size in Sliding Window Algorithm for Predicting Domestic Power Consumption in a Residential Building (uses UCI)
- **Authors:** Dimpal Tomar, Pradeep Tomar, Arpit Bhardwaj, G R Sinha
- **Year:** 2022 (published 2 March 2022)
- **Venue:** Computational Intelligence and Neuroscience, vol. 2022, article 7216959 (PMC8906985)
- **DOI:** https://doi.org/10.1155/2022/7216959
- **Objective:** Forecast household electricity consumption of a single residential building, with a "best N window size" selection in a sliding-window scheme.
- **Methodology:** LSTM and CNN models with tuned hyperparameters. The UCI household electric power consumption dataset (Sceaux, France, Dec 2006 to Nov 2010; 2,075,259 observations) was downsampled to daily resolution, with missing values (1.25%) imputed by the median. The window size is chosen as the number of past days giving the lowest prediction error.
- **Key findings (as reported):** The best LSTM reached RMSE 0.0693 (MSE 0.0048, R2 0.9679) and the best CNN reached RMSE 0.0836. The best window sizes were 7, 12 and 14 days for LSTM and 4, 5 and 8 days for CNN.
- **Limitations:** No dedicated limitations section. The authors list future work: automating hyperparameter tuning, adding building and occupancy features, and studying other time resolutions. **Reviewer's observation:** single house, daily resolution, one-day-ahead scenario. This is a forecasting paper, not anomaly detection.

### 3. Forecasting Electricity Load With Hybrid Scalable Model Based on Stacked Non Linear Residual Approach (uses UCI)
- **Authors:** Ayush Sinha, Raghav Tayal, Aamod Vyas, Pankaj Pandey, O. P. Vyas
- **Year:** 2021 (published 26 November 2021)
- **Venue:** Frontiers in Energy Research, vol. 9, article 720406
- **DOI:** https://doi.org/10.3389/fenrg.2021.720406
- **Objective:** Improve multivariate electricity load forecasting with a hybrid model.
- **Methodology:** VAR-CNN-LSTM (VACL): Vector Auto Regression models the linear component, and a CNN-LSTM models the non-linear residuals. It is compared with MLP, CNN, LSTM, MV-KWNN, MV-ANN, hybrid CNN-LSTM, VAR and ARIMAX using MSE, RMSE and MAE. Datasets: UCI Household Power Consumption (per-minute, 2006 to 2010, seven series) and Ontario Electricity Demand.
- **Key findings (as reported):** VACL performed best on both datasets.
- **Limitations (stated):** Hyperparameter tuning (neurons, learning rate) took considerable effort and time. Only short-term forecasting was tested. More advanced hyperparameter optimization is left as future work.

### 4. Intelligent Room-Based Identification of Electricity Consumption with an Ensemble Learning Method in Smart Energy (uses UCI)
- **Authors:** Vincent Le, Joshua Ramirez, Miltiadis Alamaniotis
- **Year:** 2021 (published 15 October 2021)
- **Venue:** Energies (MDPI), vol. 14, no. 20, article 6717
- **DOI:** https://doi.org/10.3390/en14206717
- **Objective:** Identify which room type a load belongs to from submeter electricity data, as an alternative to appliance-level identification (which the authors argue is very hard in complex smart-home profiles).
- **Methodology:** An ensemble of four CNNs and four k-NN models (one of each per season) combined by majority vote. Data: the UCI individual household electric power consumption dataset (a Paris home, three submeters for kitchen, laundry room and HVAC/water-heater room; minute-level, four years, over two million samples).
- **Key findings (as reported):** The ensemble was more accurate than the individual CNN and KNN models.
- **Limitations:** No dedicated section. **Reviewer's observation (from the text):** single household. Each season's model was evaluated on one holdout year (2010), and the ensemble was tested on one week per season. The tie-break rule favouring submeter 1 or 2 was chosen by the authors because submeter 3 tends to be over-predicted. The authors list forecasting, other ML tools and energy-saving verification as future work. Not an anomaly detection paper.

### 5. Feature Extraction of Anomaly Electricity Usage Behavior in Residence Using Autoencoder (not UCI)
- **Authors:** Chia-Wei Tsai, Kuei-Chun Chiang, Hsin-Yuan Hsieh, Chun-Wei Yang, Jason Lin, Yao-Chung Chang
- **Year:** 2022 (published 30 April 2022)
- **Venue:** Electronics (MDPI), vol. 11, no. 9, article 1450
- **DOI:** https://doi.org/10.3390/electronics11091450
- **Objective:** Improve anomaly detection on residential smart-meter data by replacing high-dimensional, redundant low-level features with autoencoder-extracted high-level features.
- **Methodology:** An undercomplete autoencoder compresses each day's 96 readings (15-minute intervals) into a 2-dimensional code (MSE loss, min-max scaling, 80:20 split). One-class SVMs (scikit-learn; nu = 0.02, assuming a 2% anomaly rate) are then trained on the high-level features and compared with ones trained on the raw 96-dimension features. Data: five residences randomly selected from 200 Taiwanese users with energy management systems, recorded per minute in 2020 and resampled to 15 minutes. It does not use UCI.
- **Key findings (as reported):** OC-SVMs on autoencoder features detected abnormal usage better than those on raw features overall, especially for irregular users. For the user with more regular usage, the difference was small.
- **Limitations (stated by authors):** The unsupervised approach gives insufficient explanatory power for abnormal behaviors. Evaluation is by visualization only, with no quantitative metrics. Only a basic autoencoder was used. Days with missing or abnormal values were deleted. The 2% anomaly assumption was not validated. **Reviewer's observation:** the paper's text is inconsistent about the SVM kernel (RBF in the background section, linear in the results section).

### 6. Anomaly Detection and Classification of Household Electricity Data: A Time Window and Multilayer Hierarchical Network Approach (not UCI)
- **Authors:** Qiang Zhao, Zheng Chang, Geyong Min
- **Year:** 2022
- **Venue:** IEEE Internet of Things Journal, vol. 9, no. 5, pp. 3704-3716
- **DOI:** https://doi.org/10.1109/JIOT.2021.3098735
- **Objective:** Detect and classify anomalies (e.g. leakage, theft, tampering, data fraud) in household smart-meter data.
- **Methodology:** A time window method turns 1-D readings into 2-D samples with periodic features. A multilayer hierarchical network (MLHN) combines feedforward networks with an autoencoder for noise filtering. An unsupervised MLHN flags anomalies by reconstruction error (RMSE), and a supervised MLHN classifies data from 20 meters. Data: REDD (Room 1), not UCI.
- **Key findings (as reported):** Higher detection and classification accuracy than the compared baselines (CNN, SVM, single feedforward network).
- **Limitations (as stated or evident):** The authors note the autoencoder is "not sensitive to abnormal electricity data with a short duration and smaller changes." **Reviewer's observation:** only REDD Room 1 was used. Anomaly validation was qualitative (compared with electric oven usage). No variance or confidence intervals were reported. Baselines were few.

### 7. Anomaly detection on household appliances based on variational autoencoders (not UCI)
- **Authors:** Marco Castangia, Riccardo Sappa, Awet Abraha Girmay, Christian Camarda, Enrico Macii, Edoardo Patti
- **Year:** 2022
- **Venue:** Sustainable Energy, Grids and Networks, vol. 32 (article 100823)
- **DOI:** https://doi.org/10.1016/j.segan.2022.100823
- **Objective:** Unsupervised detection of abnormal appliance operation cycles.
- **Methodology:** A convolutional VAE (6 conv layers + 2 dense latent layers; 6 transposed conv layers) is trained on dishwasher, washing machine and dryer power signatures from the ECO dataset (6 Swiss households, 1 Hz). Synthetic fault-like anomalies are injected. A cycle is flagged when reconstruction error exceeds the mean training error plus three standard deviations. The baseline is a one-class SVM using energy and duration. Evaluation uses 5-fold cross-validation.
- **Key findings (as reported):** The VAE beat the OC-SVM, with F1 above 90% in all three use cases (e.g. dryer accuracy 0.98 vs 0.84; dishwasher 0.95 vs 0.91; washing machine 0.92 vs 0.88). Scoring takes under 5 ms per cycle.
- **Limitations (stated by authors):** Unseen operating programs may cause false positives. A long monitoring period is needed to learn normal behavior (training was under six months here). The anomalies are synthetic and the test sets balanced, which is not realistic. Validation on real faulty appliances is future work.

### 8. A Review of Smart Grid Anomaly Detection Approaches Pertaining to Artificial Intelligence (survey)
- **Authors:** Marcelo Fabian Guato Burgos, Jorge Morato, Fernanda Paulina Vizcaino Imacaña (byline order on the page; the page's metadata lists only Vizcaino Imacaña)
- **Year:** 2024 (published 31 January 2024)
- **Venue:** Applied Sciences (MDPI), vol. 14, no. 3, article 1194
- **DOI:** https://doi.org/10.3390/app14031194
- **Objective:** Review AI-based anomaly detection studies in smart grids.
- **Methodology:** Literature review of studies published 2011 to 2023, organized into seven study areas (including data integrity attacks, unusual consumption, network intrusions, infrastructure anomalies).
- **Key findings (as reported):** Cybersecurity is the most studied area. ML, deep learning, SVMs, decision trees and neural networks are the most common methods. There is a trend toward hybrid frameworks and newer approaches (federated learning, hyperdimensional computing, graph-based methods).
- **Limitations (stated by authors):** The seven-category classification may be incomplete and some papers fit several categories. Solutions are hard to compare across scenarios. Solutions are not universal (geography, infrastructure, regulation). Federated learning performed worse than centralized models when client data distributions differed. Some hybrid models are computationally costly.

---

### Additional verified papers (reserve, not in the 8)
- **Smart Meter Data Anomaly Detection Using Variational Recurrent Autoencoders with Attention.** Wenjing Dai, Xiufeng Liu, Alfred Heller, Per Sieverts Nielsen. INTAP 2021, Springer CCIS vol. 1616, pp. 311-324, 2022. DOI https://doi.org/10.1007/978-3-031-10525-8_25 (from the DTU Orbit page). Unsupervised variational recurrent autoencoder with attention. Reported to outperform a VAE baseline and four other unsupervised methods on a synthetic dataset, and validated on water supply temperature data from an industrial heating plant (not household data).
- **Time Series Anomaly Detection in Smart Homes: A Deep Learning Approach.** Somayeh Zamani, Hamed Talebi, Gunnar Stevens. AMLTS'22 workshop at CIKM 2022. 1D-CNN and TCN autoencoders on REFIT dishwasher data (not UCI). The TCN model performed better. No DOI was listed; the CEUR paper is at https://ceur-ws.org/Vol-3375/paper8.pdf. The authors say the results are preliminary and that no suitable labeled anomaly dataset exists.

---

## Verification note
- **Fetched and read** (publisher, PMC, Frontiers, PLOS, institutional repository or CEUR pages): Tsai et al. (mdpi.com/2079-9292/11/9/1450, fetched twice); Kea et al. (journals.plos.org article page and printable file); Tomar et al. (pmc.ncbi.nlm.nih.gov/articles/PMC8906985); Sinha et al. (frontiersin.org PDF); Le et al. (mdpi.com/1996-1073/14/20/6717); Zhao et al. (jyx.jyu.fi repository PDF); Castangia et al. (iris.polito.it repository PDF); Burgos et al. (mdpi.com/2076-3417/14/3/1194); Dai et al. (arxiv.org/abs/2206.07519 and orbit.dtu.dk); Zamani et al. (arxiv.org/abs/2302.14781 and ceur-ws.org).
- **Crossref and doi.org could not be used.** The Crossref API was blocked by the egress proxy (HTTP 403 from Bash) and WebFetch refused api.crossref.org and doi.org as not on the allowlist. Every DOI above was therefore read from the fetched publisher or repository page, not resolved through Crossref.
- **Limits of the fetch tool:** It returns summaries, so author lists, venues, volumes and DOIs were read as stated on the pages, but the abstracts are paraphrases, not verbatim copies. Check the exact wording against the publisher pages before quoting. The PLOS article page itself did not show DOI or volume; those came from the printable version.
- **Not fetchable:** The Springer review s10462-025-11429-x returned a client error and is excluded. Several arXiv-only papers had no DOI or venue on their pages (Zhang et al. survey, Maitra et al. convolutional autoencoder, Banik et al. review) and were left out for lack of verifiable venue details.
- **Paper 1 is the closest match** to your project: autoencoder reconstruction error on the UCI dataset resampled to hourly records. Papers 2 to 4 are UCI users but are forecasting or classification papers.

---

## Real-world energy monitoring applications (official pages fetched)
1. **Sense Home Energy Monitor.** https://sense.com/sense-home-energy-monitor. The page says it is a way to get the Sense Home app, which analyzes a home's electrical currents more than a million times per second to show real-time energy use and identify appliances by their electrical signatures.
2. **Emporia Vue.** https://emporiaenergy.com/energy-monitors/. The page says the Vue mounts in the home's breaker box to show which circuits use the most power, flag abnormal usage, and act as a hub for smart home automation.
3. **Bidgely (True Disaggregation).** https://bidgely.com/disaggregation. The page says it applies AI and machine learning to whole-home meter data to infer individual appliance usage, giving utilities appliance-level insight without customer-side sensors.


---

## Literature review summary

### Existing approaches
* **Reconstruction-based deep models** (autoencoders, variational/recurrent autoencoders) trained on mostly-normal data, scoring by reconstruction error (Papers 1, 5, 6, 7).
* **Hybrid pipelines**: autoencoder features + classical detector such as one-class SVM (Paper 5); federated autoencoders with automatic threshold selection (Paper 1).
* **Forecasting-oriented work on the same UCI data** (LSTM/CNN/VAR hybrids, room-level identification) which models consumption but does not itself detect anomalies (Papers 2-4).
* **Surveys** show that smart-grid anomaly detection is dominated by security topics and ML/DL methods, with growing interest in hybrid and federated schemes (Paper 8).

### Common limitations
* Evaluation relies on **synthetic or manually injected anomalies** (Papers 1, 7) or on visual inspection (Papers 5, 6) because verified anomaly labels rarely exist.
* Many studies use **a single household or small data sets** and one time split.
* Methods are often **hard to explain** to a household user (Paper 5 notes limited explanatory power).
* Short-duration or small deviations may be missed by autoencoders (Paper 6); unseen but legitimate operating modes cause false positives (Paper 7).
* Most papers stop at a model; few deliver an **end-user tool** with the trained model connected to an interface.

### Research gap
A small, reproducible, **chronologically validated** pipeline that (i) uses the public UCI household data at an interpretable hourly level, (ii) is honest about the absence of labels, (iii) explains *which measurement* made an hour unusual, and (iv) is packaged as a usable application.

### How SmartEnergy addresses the gap (and what it does not claim)
| Gap | SmartEnergy |
|---|---|
| Leakage / unrealistic splits | Strict chronological split: train 2006-2008, validation 2009, test 2010; scaler and profiles fitted on training data only |
| Label absence | No accuracy/F1 claimed; reconstruction-based measures, a statistical baseline, a linear (PCA) reference and clearly labelled synthetic stress tests |
| Explainability | Per-feature reconstruction error shows the main driver of each alert; Insights page turns this into checks the user can make |
| Model-to-user gap | Saved model + preprocessing used by a Streamlit app that scores uploaded raw UCI-format files |
| Normal data not assumed | Training hours with extreme context-adjusted demand are excluded and counted |

It is a **mini-project**: it does not introduce a new algorithm and does not outperform published methods; its contribution is a transparent, working application of an established technique to the UCI household data.

---

## References (as cited above)
1. Kea K., Han Y., Kim T.-K. (2023). Enhancing anomaly detection in distributed power systems using autoencoder-based federated learning. *PLOS ONE* 18(8): e0290337. https://doi.org/10.1371/journal.pone.0290337
2. Tomar D., Tomar P., Bhardwaj A., Sinha G. R. (2022). Deep Learning Neural Network Prediction System Enhanced with Best Window Size in Sliding Window Algorithm for Predicting Domestic Power Consumption in a Residential Building. *Computational Intelligence and Neuroscience* 2022: 7216959. https://doi.org/10.1155/2022/7216959
3. Sinha A., Tayal R., Vyas A., Pandey P., Vyas O. P. (2021). Forecasting Electricity Load With Hybrid Scalable Model Based on Stacked Non Linear Residual Approach. *Frontiers in Energy Research* 9: 720406. https://doi.org/10.3389/fenrg.2021.720406
4. Le V., Ramirez J., Alamaniotis M. (2021). Intelligent Room-Based Identification of Electricity Consumption with an Ensemble Learning Method in Smart Energy. *Energies* 14(20): 6717. https://doi.org/10.3390/en14206717
5. Tsai C.-W., Chiang K.-C., Hsieh H.-Y., Yang C.-W., Lin J., Chang Y.-C. (2022). Feature Extraction of Anomaly Electricity Usage Behavior in Residence Using Autoencoder. *Electronics* 11(9): 1450. https://doi.org/10.3390/electronics11091450
6. Zhao Q., Chang Z., Min G. (2022). Anomaly Detection and Classification of Household Electricity Data: A Time Window and Multilayer Hierarchical Network Approach. *IEEE Internet of Things Journal* 9(5): 3704-3716. https://doi.org/10.1109/JIOT.2021.3098735
7. Castangia M., Sappa R., Girmay A. A., Camarda C., Macii E., Patti E. (2022). Anomaly detection on household appliances based on variational autoencoders. *Sustainable Energy, Grids and Networks* 32: 100823. https://doi.org/10.1016/j.segan.2022.100823
8. Guato Burgos M. F., Morato J., Vizcaino Imacana F. P. (2024). A Review of Smart Grid Anomaly Detection Approaches Pertaining to Artificial Intelligence. *Applied Sciences* 14(3): 1194. https://doi.org/10.3390/app14031194
Dataset: Hebrail G., Berard A. (2006). Individual Household Electric Power Consumption [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption (verify the citation/DOI on the dataset page).

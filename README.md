# AI-Enabled 6G Sub-Band Full Duplex (SBFD) Communication Research Project

This repository contains the research paper, synthetic 6G traffic generation scripts, and deep learning time-series forecasting notebooks for **dynamic sub-band resource allocation in 6G Sub-Band Full Duplex (SBFD) systems**.

## 📄 Research Paper

**Title:** *Sub-Band Full Duplex Resource Allocation: A Predictive Deep Reinforcement Learning Approach* (`2605.14339v1.pdf`)  
**Authors:** Abhiram D, Aiswarya Rajan, Arin Shemeem, Vipindev Adat Vasudevan, Abdulla P  
**Affiliations:** School of Engineering, Cochin University of Science and Technology (CUSAT), India; Adat Nextwave Consulting, India; Global Young Researchers' Academy (GYRA), USA  
**Preprint:** `arXiv:2605.14339v1 [cs.NI]` (May 2026)

### Abstract & Key Contributions
Legacy static and semi-static TDD/SBFD configurations fail to adapt to bursty, asymmetric 6G traffic. This work introduces a two-stage predictive reinforcement learning framework:

1. **Hybrid 1D-CNN + Bi-LSTM Traffic Forecasting:** Uses a 30-slot sliding window to forecast 10 future Uplink (UL) and Downlink (DL) traffic slots via stitched continuous forecasting.
2. **DDQN-Based Dynamic Sub-Band Scheduling:** Models SBFD split allocation as a Markov Decision Process (MDP) with a 22-dimensional state vector (20 predicted UL/DL slots + 2 normalized queue states) and 5 discrete UL:DL split ratios (`40:60`, `30:70`, `20:80`, `10:90`, `0:100`).
3. **Proactive Queue Management:** Combines geometric mean satisfaction rewards with switching and queue-overflow penalties to eliminate jitter and spectrum waste.

### Key Results (Paper Evaluation on 1M-Record MMPP Dataset)
| Metric | Proposed (Bi-LSTM + DDQN) | Baseline Comparison |
| :--- | :--- | :--- |
| **UL Forecast MAE** | 969 bits/slot (0.97% of capacity) | — |
| **DL Forecast MAE** | 849 bits/slot (0.85% of capacity) | — |
| **UL Queue Buildup** | Empty at peak load | **>90% reduction** overall (100% at peak) vs. Static (20:80) |
| **Peak UL Utilization** | **100%** | 66.7% (Static 20:80) |
| **Active DL Throughput** | 70,000 bits/slot (70% split) | **+14.9% gain** (+9,100 bits/slot) vs. SAC-Discrete (60.9% fixed) |

---

## 📂 Repository Contents

| File | Description |
| :--- | :--- |
| `2605.14339v1.pdf` | Full IEEE-formatted research manuscript detailing the SBFD system model, hybrid 1D-CNN/Bi-LSTM forecaster, DDQN scheduler, and comparative evaluation against Static and SAC-Discrete baselines. |
| `dataset_generation.ipynb` | Synthetic 6G SBFD traffic generator (`0.5 ms` slot resolution). Simulates circadian daily cycles, periodic video streaming bursts, Pareto web browsing spikes, correlated UL ACKs (2-slot delay), AR(1) UL uploads, URLLC spikes, and bufferbloat-driven RTT. Exports 1-hour (7.2M rows) and 24-hour CSV datasets. |
| `ar1_6hours.ipynb` | Deep 3-layer LSTM forecasting pipeline trained on 6-hour AR(1) traffic (`ar1_process_6h_0p5ms.csv`, 43.2M rows at `0.5 ms` slots). Uses `StandardScaler`, `lookback=25`, `future_steps=8`, Huber loss, `ReduceLROnPlateau`, and `EarlyStopping` to forecast UL and DL traffic. |
| `LSTM.ipynb` | Multi-step LSTM forecasting notebook trained on `1 ms` resampled network traces (`resampled_1ms_smart.csv`). Features a custom gap-detecting `TimeseriesGenerator`, cyclical time encodings (`time_sin`, `time_cos`, `dayofweek`, `is_weekend`), `lookback=200`, and `future_steps=10` to predict `slot_D`, `slot_U`, `Length`, and `RTT`. |
| `LSTM_50.ipynb` | Multi-step LSTM experimentation notebook for 50-second `0.5 ms` UL/DL traffic (`lstm_input_ul_dl_oldstyle_50s_0p5ms.csv`) and multi-feature forecasting (`lookback=500`, `future_steps=10`) with 3-layer LSTM (`128 → 64 → 32`), MSE loss, and color-coded UL/DL forecast visualization. |

---

## 🛠️ Tech Stack & Dependencies

The notebooks are designed to run on **Google Colab (GPU / T4)** with Google Drive mounted for dataset and model checkpoint storage.

- **Python 3.x**
- **Deep Learning:** `tensorflow`, `keras` (with `tf.distribute.MirroredStrategy`)
- **Data Processing:** `numpy`, `pandas`, `scikit-learn` (`MinMaxScaler`, `StandardScaler`), `joblib`
- **Visualization:** `matplotlib`

Install dependencies locally via:
```bash
pip install numpy pandas scikit-learn tensorflow matplotlib joblib
```

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/ArinShemeem/AI-Enabled-6G-SBFD-Communication-Research-Project-.git](https://github.com/ArinShemeem/AI-Enabled-6G-SBFD-Communication-Research-Project-.git)
   cd AI-Enabled-6G-SBFD-Communication-Research-Project-
   ```
2. **Generate synthetic 6G traffic (optional):**
   Open and run `dataset_generation.ipynb` to generate `realistic_6g_sbfd_traffic.csv` (1 hour) or `realistic_6g_traffic_dataset.csv` (24 hours).
3. **Train and evaluate forecasting models:**
   - Update the CSV file paths in `ar1_6hours.ipynb`, `LSTM.ipynb`, or `LSTM_50.ipynb` to point to your local or Google Drive dataset directory.
   - Run the notebooks to train the LSTM models, save `.keras` weights and scalers (`.pkl` / `.joblib`), and plot multi-step UL/DL traffic forecasts.

---

## 📖 Citation

If you use this work or code in your research, please cite:

```bibtex
@article{abhiram2026sbfd,
  title={Sub-Band Full Duplex Resource Allocation: A Predictive Deep Reinforcement Learning Approach},
  author={Abhiram, D and Rajan, Aiswarya and Shemeem, Arin and Vasudevan, Vipindev Adat and Abdulla, P},
  journal={arXiv preprint arXiv:2605.14339},
  year={2026}
}
```

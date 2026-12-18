# Trust the Fill · Where can we trust a filled AFM scan?

**Tedi Naqo · ML for Microscopy Hackathon 3 · Challenge 1.27**

An atomic force microscope (AFM) can skip a line, lose individual pixels or stop entirely. This project predicts surface height and uncertainty in nanometers at **284,497 missing pixels** across 21 scans. All 1,091,759 recorded heights remain unchanged.

On the organizer's hidden measurements, the final model reduced normalized root mean square error (NRMSE) by **15.25%** and continuous ranked probability score (CRPS) by **57.84%** relative to nearest-neighbor filling. It improved height estimates for five of the six mask types. **Early stops remain the weak point.** If a feature lies beyond the last measured row, reacquire that region before measuring the feature.

[Challenge guide](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images/Introduction.md) · [Analysis notebook](notebooks/trust_the_fill.ipynb) · [Official results](results/blend_official.json)

## Official comparison

The scorer evaluates the original masked pixels of 21 single-channel 256 × 256 AFM height scans. It normalizes RMSE and CRPS by each true scan's height range, averages scans within each mask type, then gives the six types equal weight. Each group has three or four scans. Results below come from the challenge server on December 17, 2026.

| Method | NRMSE ↓ | CRPS ↓ | Calibration error ↓ | 90% coverage | SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Nearest pixel](results/nearest_official.json) | 0.03401 | 0.03580 | 0.18327 | 98.20% | 0.8105 |
| [Original local GP](results/gp_official.json) | 0.03109 | 0.01680 | 0.11984 | 94.44% | 0.8159 |
| [Directional GP](results/directional_official.json) | 0.03067 | 0.01599 | 0.04872 | 89.43% | 0.8185 |
| [Final model with boundary blend](results/blend_official.json) | **0.02883** | **0.01509** | **0.04733** | **89.88%** | **0.8290** |

![Official normalized height error and percentage change by mask](results/official_errors.png)

The largest improvement came from dropped pixels, with 85.54% lower NRMSE. In large gaps, the original local Gaussian process (GP) lost to the baseline, while the final model lowered error by 9.84%. For early stops, blending reduced the directional model's NRMSE from 0.11407 to 0.10300. Copying the last measured row still did better at 0.09865.

### Can we trust the uncertainty?

CRPS scores the entire predictive distribution. It rewards narrow predictions only when the observations support them. The final model improved CRPS in all six groups. The score reduction compares against a simple baseline with one uncertainty value per scan. Compared with the stronger original GP, the final model lowered CRPS by 10.15% and NRMSE by 7.29%.

![Official coverage by mask with a 90 percent target](results/coverage.png)

A prediction interval of mean ± 1.645 standard deviations should include about 90% of hidden heights. The overall figure of 89.88% hides undercoverage in large gaps (86.82%) and small holes (87.73%). Calibration error, the mean absolute gap between nominal and achieved coverage across 50%, 80%, 90% and 95% intervals, fell 74.18% versus nearest neighbor. Structural similarity (SSIM) measures preservation of image structure.

## Reproduce the experiment

Tested on Apple Silicon with Python 3.13.2. From the repository root on macOS or Linux, run these commands in order.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/challenge.py
.venv/bin/python src/reconstruct.py
.venv/bin/python src/stop_study.py
.venv/bin/python src/test_reconstruct.py -v
.venv/bin/python src/figures.py
```

- **Inputs.** The first download needs the organizer's [Hugging Face Space](https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring). If unavailable, place the organizer's `afm_height.npz` and `afm_height_manifest.json` under `data/`. All later steps above run offline. The archive excludes input scans and full prediction arrays.
- **Outputs.** `data/blend.npz` contains the final 21 pairs of 256 × 256 arrays. Keys are the scan ID followed by `__mean` or `__std`. The three comparison files are `nearest.npz`, `gp.npz` and `directional.npz`. Observed heights are copied with zero uncertainty by construction. This convention says nothing about instrument noise. `results/fills.png` shows scans 0002 and 0005 after running the figures script.
- **Explore.** In VS Code, select the project .venv interpreter and kernel. Run [the notebook](notebooks/trust_the_fill.ipynb) after downloading the data. Change `scan_id` to inspect another scan. The notebook fits one scan locally and reads archived official results. It makes no uploads.
- **Optional private scoring.** To send the final missing-pixel predictions to the challenge server again, run `.venv/bin/python src/score.py --method blend --output results/recheck.json`. This requires network access. Existing scores are protected against overwriting. Reproducing the analysis does not require rescoring.

## How the model works

1. **Establish two baselines.** Nearest neighbor copies the closest observed pixel and assigns the scan's measured standard deviation to every gap. The original GP estimates similarity as a function of distance alone and conditions on the 12 closest measured points.
2. **Learn direction from each surface.** Neighboring heights often vary less along a ridge than across it. The model standardizes observed heights and estimates semivariance, half the average squared difference, at nine spacings horizontally, vertically and along both diagonals when pairs exist. Least squares on log semivariance fits two length scales, a shear, a smoothness exponent and a noise fraction. No complete training images are required.
3. **Choose observations around each gap.** For narrow gaps, the GP uses the 12 nearest observations in the learned distance. For large holes and early stops, it projects probes from the center and two rings onto observed pixels. Radii are 0.7 and 2.4 times the nearest measurement distance. Removing duplicates leaves up to 25 measurements. The GP returns conditional mean and standard deviation.
4. **Calibrate narrow gaps.** Within the available pixels, a second mask simulates missing measurements. Standard deviations scale with local height variation and a factor derived from the 90th percentile of absolute standardized errors on these inner gaps. This step never sees the outer validation targets. Large holes and early stops have too few distinct examples per scan for this adjustment.
5. **Handle early stops.** The final prediction weights the directional GP at 75% and the last measured row at 25%. Where the two disagree, the prediction variance increases by 0.75 × 0.25 × their squared difference. This follows from matching the first two moments of two normal distributions with equal within-component variance. Other mask types keep the directional predictions.

## Local checks and limitations

The [primary holdout](results/local.json) shifts irregular masks by 91 rows and 67 columns, removes alternating observed scan lines or hides the last 54 observed rows. The [alternate holdout](results/local_alternate.json) uses a different shift, 24 random measured rows, 20% random pixel dropout or the first 42 rows for a reversed stop. Only newly withheld pixels count. Local normalization uses the original observed height range. These checks reuse the same scans.

| Local check | Nearest NRMSE | Original GP | Directional GP | Final model |
| --- | ---: | ---: | ---: | ---: |
| Primary | 0.04060 | 0.03162 | 0.02730 | 0.02751 |
| Alternate | 0.03118 | 0.02724 | 0.02325 | 0.02260 |

The blend was slightly worse than the directional GP on the primary holdout. To evaluate boundary persistence, the [stop study](results/stop_study.json) tested five missing heights (24, 42, 54, 67 and 77 rows) in both scanning directions on three partial scans. Across these 30 related tests, 25% boundary weight had the lowest average NRMSE and CRPS among 0%, 25%, 50%, 75% and 100%. The same trials selected and assessed the weight, so this is exploratory evidence.

The organizer's scores informed model development and selection. The hidden heights themselves never entered training. The results describe this benchmark, with no independent estimate for new materials or other modalities. Sharp edges can blur, and a plausible continuation may hide unexpected features.

## Credits

Challenge by Aditya Raghavan, University of Tennessee, Knoxville. AFM height scans from the Kalinin group via [DTMicroscope](https://github.com/pycroscopy/DTMicroscope). Developed with OpenAI Codex.

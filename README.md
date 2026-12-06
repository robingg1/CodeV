<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/codev-wordmark-dark.svg">
    <img src="assets/codev-wordmark-light.svg" alt="CodeV" width="300">
  </picture>
</p>

<h1 align="center">Taming Video Generation via Agentic Coding</h1>

<p align="center">
  <a href="https://codev-project.github.io/"><img src="https://img.shields.io/badge/HomePage-175E91?style=for-the-badge" alt="HomePage"></a>
  <a href="https://codev-project.github.io/paper.pdf"><img src="https://img.shields.io/badge/Paper-A04C0B?style=for-the-badge" alt="Paper"></a>
  <a href="https://codev-project.github.io/#results"><img src="https://img.shields.io/badge/CodeV--Bench-256849?style=for-the-badge" alt="CodeV-Bench"></a>
</p>

<p align="center">
  Longbin Ji<sup>*</sup>, Wenxue Li<sup>*</sup>, Kaifei Wang<sup>*</sup>, Yujia Zhang<sup>*</sup>, Jiaqi Xu,<br>
  Songlian Li, Xiaodi Li, Le Wang, Quande Liu<sup>†</sup>, Xi Chen
</p>

<p align="center">
  <strong>Online Video BU, Tencent</strong><br>
  <sub>* Equal contribution · † Corresponding author</sub>
</p>

https://github.com/user-attachments/assets/d96dd3e0-c874-4502-9854-ebfafc2f533b

## Features

![CodeV system overview showing proxy generation via agentic coding and generalized proxy rendering.](assets/codev-overview.png)

- **CodeV-Harness** plans the shot, binds motion to characters, builds the proxy, and revises it after verification.
- **CodeV-Render** uses the proxy to guide the final video across different levels of geometric detail.

## CodeVid-Bench

![Figure 4 from the paper. A timed video request, the constraint taxonomy, and benchmark statistics.](assets/codevid-bench.png)

### Benchmark results

![CodeVid-Bench: constraint satisfaction, motion quality, scene-state consistency and overall score.](assets/codevid-bench-four-metrics.png)

![VGIF-Bench: constraint satisfaction, motion quality, scene-state consistency and overall score.](assets/vgif-bench-scores.png)

Each dimension averages its three submetrics. Overall scores are reported in Tables 1 and 2.

<details>
<summary>Table 1 · CodeVid-Bench detailed results (60 requests)</summary>

| Dimension | Metric | MiniMax-H3 | Seedance 2.5 | CodeV-Render | CodeV |
|---|---|---:|---:|---:|---:|
| Constraint satisfaction | Action accuracy | 0.799 | 0.819 | 0.775 | **0.870** |
|  | Camera accuracy | 0.813 | 0.847 | 0.826 | **0.891** |
|  | Instruction following | 0.610 | 0.712 | 0.645 | **0.764** |
| Motion quality | Action completeness | 0.760 | 0.759 | 0.725 | **0.799** |
|  | Body integrity | 0.964 | **0.974** | 0.961 | 0.957 |
|  | Motion naturalness | 0.694 | **0.735** | 0.676 | 0.733 |
| Scene-state consistency | Environment consistency | 0.787 | **0.835** | 0.792 | 0.831 |
|  | State-change persistence | 0.685 | 0.673 | 0.670 | **0.693** |
|  | Scene consistency rate | 0.167 | 0.283 | 0.183 | **0.300** |
| Visual quality | Visual quality | 0.736 | **0.826** | 0.781 | 0.808 |
| Overall | Overall score | 0.733 | 0.778 | 0.739 | **0.791** |

</details>

<details>
<summary>Table 2 · VGIF-Bench detailed results (50 requests)</summary>

| Dimension | Metric | MiniMax-H3 | Seedance 2.5 | CodeV |
|---|---|---:|---:|---:|
| Constraint satisfaction | Action accuracy | 0.823 | 0.855 | **0.899** |
|  | Camera accuracy | 0.938 | **1.000** | **1.000** |
|  | Instruction following | 0.809 | 0.813 | **0.868** |
| Motion quality | Action completeness | 0.902 | 0.903 | **0.910** |
|  | Body integrity | 0.960 | **0.996** | 0.984 |
|  | Motion naturalness | 0.879 | **0.958** | 0.899 |
| Scene-state consistency | Environment consistency | 0.946 | 0.967 | **0.978** |
|  | State-change persistence | 0.890 | 0.935 | **0.960** |
|  | Scene consistency rate | 0.938 | 0.976 | **0.978** |
| Visual quality | Visual quality | **0.540** | 0.519 | 0.522 |
| Overall | Overall score | 0.810 | 0.829 | **0.836** |

</details>

## Release Checklist

- [ ] Open-source CodeV-Harness
- [ ] Release CodeVid-Bench
- [ ] Open-source CodeV-Render

# CodeV: Taming Video Generation via Agentic Coding

[![HomePage](https://img.shields.io/badge/HomePage-175E91?style=for-the-badge)](https://codev-project.github.io/) [![Paper](https://img.shields.io/badge/Paper-A04C0B?style=for-the-badge)](https://codev-project.github.io/paper.pdf) [![CodeV-Bench](https://img.shields.io/badge/CodeV--Bench-256849?style=for-the-badge)](https://codev-project.github.io/#results)

Longbin Ji, Wenxue Li, Kaifei Wang, Yujia Zhang, Jiaqi Xu, Songlian Li, Xiaodi Li, Le Wang, Quande Liu, and Xi Chen  
Online Video BU, Tencent

## Demo

[![Animated preview of the CodeV project film](assets/codev-demo.webp)](https://codev-project.github.io/promo/three-dimensions.mp4)

[Watch the full film with sound](https://codev-project.github.io/promo/three-dimensions.mp4) · [Explore the interactive examples](https://codev-project.github.io/#showcase)

## Features

CodeV translates a video request and its visual references into an executable 3D scene. The scene acts as a proxy for the final shot, making camera paths, character motion, and changes in scene state visible before rendering.

- **Camera and action control.** Follow a drawn camera route around Big Ben, send a ball between two players, or bank a red ball off the cushion to sink the eight.
- **CodeV-Harness** plans the shot, binds motion to characters, builds the proxy, and revises it after verification. [Watch the six-step walkthrough](https://codev-project.github.io/#proxy-build)
- **CodeV-Render** uses the proxy to guide the final video across different levels of geometric detail. [Explore the rendering examples](https://codev-project.github.io/#renderer)

## CodeVid-Bench

CodeVid-Bench evaluates 60 video requests across instruction following, motion quality, scene consistency, and visual quality. The project page includes the aggregate scores and synchronized video comparisons. [Benchmark results](https://codev-project.github.io/#results) · [Video comparisons](https://codev-project.github.io/#compare)

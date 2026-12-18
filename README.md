# PVQ Manipulation 
---
[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-PDF-blue.svg)](https://ieeexplore.ieee.org/document/10888012)
[![ISCA DOI](https://img.shields.io/badge/ISCA/DOI-10.21437/Interspeech.2025--1443-blue.svg)](https://doi.org/10.21437/Interspeech.2025-1443)
[![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-yellow?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/fgnt-upb/pvq_manipulation)

Voice quality manipulation aims at modifying perceptual characteristics of speech such as breathiness, creakiness, or related voice attributes, while preserving linguistic content and speaker identity.
This repository provides a research-oriented pipeline for controllable voice quality manipulation based on text-to-speech (TTS). You can also try the model interactively on Hugging Face Spaces [![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-yellow?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/fgnt-upb/pvq_manipulation).

The system is built on top of a TTS backbone and introduces a dedicated manipulation block, which enables targeted modification of voice qualities.
The manipulation is realized via a conditioned manipulation module based on Continuous Normalizing Flows (CNFs), allowing for smooth and interpretable control over continuous voice quality dimensions.

# TTS Backend and Compatibility
The TTS backend is based on YourTTS, which is supported for Python versions below 3.12.

For Python versions 3.12 and newer, the system automatically switches to Coqui-TTS.

Currently, only [Coqui-TTS](https://github.com/idiap/coqui-ai-TTS) up to version 0.27 is supported. Later versions introduced substantial changes to the codebase and APIs that are not yet compatible with this project.

> **_NOTE:_**
This repository is under active development. The core voice quality manipulation pipeline is functional and can already be used for experimental studies and demonstrations.
Ongoing work focuses on improving documentation, code structure, and usability.
A Jupyter notebook showcasing an example voice quality manipulation is provided and serves as the main point of reference at this stage.
If you encounter version mismatches, backend-specific limitations, or unexpected behavior, please feel free to open an issue so it can be tracked and addressed by the community.


## Installation

```sh
git clone https://github.com/fgnt/pvq_manipulation.git
cd pvq_manipulation

pip install -e .

gh release download v2.0.0 --repo fgnt/pvq_manipulation --dir ./saved_models
```

## Windows notes
```sh
git clone https://github.com/fgnt/padertorch.git
cd padertorch
pip install -e .
```

## Manipulation of Voice 
To get started, you can either use `app.py` with Gradio or follow the examples in `Example_Notebook.ipynb`.

Starting the app using Gradio:

```sh
gradio app.py

# if you are using windows
gradio .\app.py
```
Gradio generates a link that you can open in your browser.
## Example Training
To train your own model, follow the toy example in the train_example folder.

## Citation
The manipulation method of manipulation Perceptual Voice Qualities was introduced in the paper ["Speech synthesis along perceptual voice quality dimensions"](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10888012)
```sh
@inproceedings{rautenberg2025speech,
  title={Speech synthesis along perceptual voice quality dimensions},
  author={Rautenberg, Frederik and Kuhlmann, Michael and Seebauer, Fritz and Wiechmann, Jana and Wagner, Petra and Haeb-Umbach, Reinhold},
  booktitle={ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2025},
  organization={IEEE}
}
```
The approach for controlling creakiness intensity was presented in the paper ["Synthesizing Speech with Selected Perceptual Voice Qualities--A Case Study with Creaky Voice"](https://www.isca-archive.org/interspeech_2025/rautenberg25_interspeech.pdf)

```sh
@inproceedings{rautenberg25_interspeech,
  title     = {{Synthesizing Speech with Selected Perceptual Voice Qualities – A Case Study with Creaky Voice}},
  author    = {Frederik Rautenberg and Fritz Seebauer and Jana Wiechmann and Michael Kuhlmann and Petra Wagner and Reinhold Haeb-Umbach},
  year      = {2025},
  booktitle = {{Interspeech 2025}},
  pages     = {1633--1637},
  doi       = {10.21437/Interspeech.2025-1443},
  issn      = {2958-1796},
}
```

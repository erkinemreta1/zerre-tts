# Zerre Kurmancî

Zerre Kurmancî is a single-voice Northern Kurdish text-to-speech model. The
ONNX release includes changes to reduce periodic buzz in voiceless consonants
and to shape phrase timing and pitch. The PyTorch checkpoint contains the
25,000-step training weights.

[Download the model and its configuration on Hugging Face](https://huggingface.co/erkint/zerre-tts-kurmanci)

## Run the ONNX model

Install Python 3.10 or later and eSpeak NG with the `ku` voice. Download
`model.onnx` and `model.json` from the model repository to the same folder.

```sh
pip install -e '.[export]'
ZERRE_LANG=ku python scripts/say_onnx.py --onnx model.onnx --voice KM01 --text 'Silav, tu çawa yî?' --output silav.wav
```

## Training

The model was initialized from [Zerre Turkish v1](https://huggingface.co/erkint/zerre-tts).
It uses 3,463 training clips, 83 validation clips and 90 test clips, drawn from
the Kurmancî readings published by [Qur’an bi Kurdî](https://quranbikurdi.com/).
The source credits Abdullah Baykal for the translation and Mehmet Emin Yiğit
for the reading. The model's voice is synthetic. The training material is
read religious text, so everyday speech may retain a reading cadence.

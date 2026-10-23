# Audio-to-Image Generation

Generates an image from an audio clip. A sound classifier labels what it hears, the most frequent labels become a text prompt, and a text-to-image model draws them.

![Pipeline diagram](Architecture%20diagram.drawio.png)

## How it works

1. **Input.** A WAV file. MP3 files are converted to WAV first with pydub.
2. **Classification.** MediaPipe's audio classifier runs YAMNet (521 AudioSet sound classes) over the clip and keeps the top label for each time segment, for example `Dog (0.26)` or `Domestic animals, pets (0.20)`.
3. **Prompt.** `get_top_categories()` counts the labels across all segments and builds a prompt from the two most frequent ones: `generate an image of Dog, Domestic animals, pets`.
4. **Image generation.** Playground v2.5 (`playgroundai/playground-v2.5-1024px-aesthetic`, an SDXL-based model) generates a 1024×1024 image with 50 inference steps and a guidance scale of 3.

## Running it

[`Complete_workflow.ipynb`](Complete_workflow.ipynb) holds the whole pipeline. It was written for Google Colab with a GPU runtime. Run the cells in order:

1. Install the dependencies and download the YAMNet model (`classifier.tflite`).
2. Upload an audio file and set `audio_file_name` to its path. To convert MP3 files, put them in `mp3/` and run the conversion cells.
3. Load the image model, then run the pipeline cells. The first run downloads the Playground v2.5 weights from Hugging Face.

## Stack

MediaPipe (YAMNet), Hugging Face Diffusers, PyTorch, pydub, SciPy

## Limitations

- The prompt carries only the two most frequent labels, so a clip with many different sounds loses detail.
- Each segment contributes only its top label, and the classifier's confidence scores are not used.
- Image generation needs a CUDA GPU (the model runs in FP16).

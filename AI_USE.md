# Appendix: where we used AI help

The assignment allows and expects AI assistants. It also says that every member
must be able to explain any line of their own code from memory at the demo, and
that "the model wrote it" is not an answer.

Fill in your own rows before submission. Javier collects this and attaches it to
the final hand-in.

## What we used

| Tool | Used for | Files it touched | Member |
|---|---|---|---|
| [TOOL] | [WHAT IT HELPED WITH] | [FILES] | [NAME] |
| [TOOL] | [WHAT IT HELPED WITH] | [FILES] | [NAME] |
| [TOOL] | [WHAT IT HELPED WITH] | [FILES] | [NAME] |

## What we did not use

Off-the-shelf OCR is not permitted as the classifier. That means no Tesseract,
no EasyOCR, no PaddleOCR, and no cloud OCR service anywhere in the reading path.
Using one costs 20 points.

The classifier in this repository is `PlateCNN` in `src/model.py`, trained by
`src/train.py` on data built by `src/emnist_loader.py`. The weights in `models/`
came from that training run and nowhere else.

Running an OCR tool beside ours and reporting where we lose is allowed and earns
credit. If we do that, the comparison lives in its own notebook and is clearly
marked as a comparison, never wired into `infer.py`.

## What each of us should be able to explain

Every member should be able to answer these about the parts they own, without
notes:

- Show me the training code and walk me through what it does.
- What is your learning rate, and why that one?
- How many layers does your model have, and what does each one do?
- What are your train, validation, and test sizes?
- How are the 36 classes spread across those splits?
- Where does a wrong read cost the client money, and how much?
- Show me a failure and tell me whether it was a cutting mistake or a reading
  mistake.

Answers to the first 5 come out of `notebooks/03_results.ipynb` and
`src/config.py`. The last 2 come out of `src/decide.py` and the reads table in
`results/reads.json`.

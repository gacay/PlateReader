# Demo runbook

10 minutes plus 5 minutes of questions. Victoria leads. King drives the machine.

Read this the morning of the demo. Do the checklist the night before.

---

## The night before

- [ ] `git clone` the repository into a fresh folder on the demo laptop and run
      `python scripts/setup_all.py`. Not the folder you have been working in.
      The whole point is to catch what is missing from the repository.
- [ ] `python -m pytest tests/ -v`. All green.
- [ ] `python -m src.webcam`. Check the camera opens and reads a card.
- [ ] Test the lighting in the actual room if you can get into it. Bright light,
      dim light, and a light behind you.
- [ ] Print the plate cards. Two sizes, in case the camera cannot resolve the
      smaller one.
- [ ] Print one card that fails on purpose. See below.
- [ ] Record the backup video. Full run: upload, webcam, a success, a failure.
- [ ] Put the backup video in the shared Drive folder and check somebody else
      can open it.
- [ ] Camera permission granted for the terminal. On macOS this is System
      Settings, Privacy and Security, Camera.
- [ ] Close Zoom, Teams, and anything else that grabs the camera.
- [ ] Charge the laptop. Bring the charger.

---

## The 10 minutes

**1. The recommendation, 1 minute.** Victoria.

Open with what you would tell the COO. Not the method. Not the accuracy. The
decision.

Something like: at our measured accuracy, Meridian can bill about X% of reads
automatically and should send the rest to a person, which costs roughly $Y a
year against $476,000 of ticket dispensers avoided.

**2. The approach, 3 minutes.** Victoria, with the pipeline diagram.

Eight stages. Name the 2 or 3 decisions you would defend:

- We draw our own plates, so we have correct answers for every test image and
  can report accuracy by picture condition.
- One sizing function is shared by training and by the camera, with a test that
  fails if they drift apart.
- The trust cutoff is the design lever, not the accuracy number.

**3. Live run, 3 minutes.** King drives.

- Start with the webcam. Hold a card in the box. Let the read settle to green.
- Take a card from the audience or the instructor if one is offered. This is the
  point of having a camera.
- Then the deliberate failure. Show it. Explain which kind of failure it is.
- Say which stage broke. Cutting mistake or reading mistake.

**4. Numbers and limits, 2 minutes.** King.

Open `notebooks/03_results.ipynb`. Show the accuracy by condition table and the
confidence split chart.

State the conditions with every number. Then name the limits without being
asked:

- We assume the plate is already cropped. We do not find it in a photo of a car.
- EMNIST is handwriting and plates are printed. We closed part of that gap by
  mixing in rendered fonts, and we report accuracy with and without.
- Plate accuracy is far below character accuracy because a 6 character plate
  needs 6 correct reads in a row.

**5. What 4 more weeks would buy, 1 minute.** Victoria. Ranked, concrete.

---

## The deliberate failure

Pick 1 card and know exactly why it breaks. Good candidates, in the order we
expect them to work:

| Card | What breaks | Which kind of failure |
|---|---|---|
| Characters printed close enough to touch | 2 characters merge into 1 blob | cutting |
| A plate with 0 and O next to each other | the model picks the wrong one | reading |
| The card held at a steep angle | boxes overlap and sort wrongly | cutting |
| The card in shadow | the threshold loses the strokes | cutting |

Do not let this be a surprise. A team that only shows successes gets asked to
produce a failure live, and it goes worse.

---

## If something dies

**The camera will not open.** Switch to the upload screen. Same code, same
results. Say so out loud: the reading path is identical, only the source of the
picture changed.

**Streamlit will not start.** Use the command line: `python -m src.infer
path/to/plate.png`. It prints the read, the confidence per character, and the
flags.

**The laptop dies.** Play the backup recording. A team that says the projector
is fighting us and here is the recording loses nothing.

**A question you cannot answer.** Say you do not know and say where you would
look. That scores better than a guess. The numbers are all in `results/`.

---

## Questions to expect

The instructor has said these will be used to grade the project.

| Question | Where the answer lives |
|---|---|
| Show me the training code | `src/train.py`, and the curves in notebook 3 |
| What is your learning rate | `src/config.py`, 0.001, Adam |
| How many layers | `src/model.py`, 2 convolution then 2 fully connected |
| Train, validation, and test sizes | printed by `src/train.py`, saved in `results/model_comparison.csv` |
| How are the classes spread | the bar chart in notebook 2 |
| What does a wrong read cost | `src/decide.py`, $8.50 per wrong bill |
| Show me a failure | the deliberate card, plus `results/reads.json` |
| Why is plate accuracy so low | the arithmetic cell in notebook 3 |

Everyone answers for the parts they own. Nobody answers for someone else.

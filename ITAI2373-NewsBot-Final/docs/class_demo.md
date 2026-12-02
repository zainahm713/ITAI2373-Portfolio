# Fifteen-minute classroom presentation
Use the submitted PowerPoint with its short native speaker notes. From the project folder run python newsbot.py before class so the model is already loaded. Keep the interactive terminal open between questions. Notebook 06 offers the same steps in separate cells.

| Time | Slides | What to show |
|---|---|---|
| 0:00–2:00 | 1–3 | Read the opening excerpt and let classmates choose tech or business. Explain how the BBC corpus was split. |
| 2:00–4:30 | 4–7 | Use a word pair to explain TF-IDF. Interpret 520/531 and the weather error. Explain why a negative quote can change tone. |
| 4:30–6:30 | 8–10 | Show NMF topic 2 and the search comparison. Read the two versions of the vote sentence. |
| 6:30–11:00 | 11–12 | Run the live dialogue below. Ask the audience which source and which sentence the Spanish response should refer to. |
| 11:00–13:00 | 13–15 | Explain the missed Houston query. Distinguish measured retrieval scores from the $400 time-saving scenario. |
| 13:00–15:00 | 16 | Invite questions. Keep the source page or the captioned demo available for a check. |

## Live dialogue
1. Type find asteroid impact. Read the first two IDs: HERA and DART.
2. Type summarize the second one. Read the sentence and open its NASA URL.
3. Type now in Spanish. Verify that the selected ID is still DART in the notebook's structured answer.
4. Type compare DART HERA. Point out the measured orbit change in NASA's 2022 account and the European follow-up in 2024.
5. Type topics nmf 2 and chart nmf 2. Check which Federal Reserve stories were grouped.
6. Type export. The JSON retains the ranked results, the selected ID and its sentence position.

For the original opening sample, use --analyze with the full two-sentence text from docs/Midterm_NewsBot.ipynb. The final classifier selected tech at 0.7304 estimated probability. VADER compound was +0.7003 and Monday was detected. Confidence and tone describe different things.

The captioned video NewsBot_Demo.mp4 shows recorded outputs from the final program. Its captions condense the printed result format for readability.

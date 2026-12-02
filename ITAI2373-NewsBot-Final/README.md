# NewsBot Intelligence System 2.0
**Zain Ahmed · ITAI 2373 · Individual final project**

An editor can search a small English/Spanish archive, select the second result, ask for a one-sentence summary, switch languages and open the source behind the answer. The application runs in a terminal or notebook. The distributed model files support offline inference after installation.

## Start
Use Python 3.12. From inside this folder:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python newsbot.py

On Windows activate with .venv\Scripts\activate. In Colab, extract the full ZIP into /content before opening a tutorial. Each tutorial includes a setup cell that finds the project and installs dependencies if needed.

## A class demonstration
Type each line in the same session. A separate CLI invocation starts a fresh conversation.

    find asteroid impact
    summarize the second one
    now in Spanish
    compare DART HERA
    topics nmf 2
    chart nmf 2
    insights
    export
    quit

For the result used in the presentation, use the exact first query. A paraphrase can change rank order. Try a natural multi-part request: “find asteroid impact and summarize the second one in Spanish”. Spanish example: “buscar la tasa de fondos federales”. For public text outside the translation memory, start the program with --live-translation.

## What was measured
The final classifier assigned 520 of 531 held-out BBC stories to the correct desk (97.93% accuracy, 0.9790 macro F1). The midterm used a different split and achieved 347/360. On ten labeled archive searches, MiniLM returned a relevant first result seven times; TF-IDF did so four times. These scores measure different tasks. The archive consists of 14 project-written news briefs linked to original source publications. Results cover this snapshot.

## Reproduce
    python -m unittest discover -v
    python -m scripts.evaluate
    python -m scripts.train

Training is optional and needs internet for the checksum-verified BBC download (or --csv PATH to the same file). Evaluation uses only bundled data and weights. In data/results, the live translation JSON records actual provider responses from three probes; rerunning them later may give different wording. The tests and notebooks do not depend on the service.

## Where to look
- notebooks/01–07: executed tutorials from data inspection to a complete conversation.
- src/: document validation, analysis, embeddings, bilingual access, conversation and export.
- data/raw/: source records, provenance and retrieval relevance labels.
- data/results/: model scores, cluster memberships, dated trends, charts, live translation examples, transcript and tests.
- docs/: user instructions, deployment, API reference, contribution record and the original midterm notebook.
- reports/: the individual technical PDF, executive PDF, three-page reflective journal and PowerPoint. The short walkthrough in docs/ demonstrates the actual CLI.

## Individual contribution
Individual submission under Zain Ahmed. ChatGPT assisted in developing the final code, writing bilingual briefs, running evaluations and preparing the submission materials. The classifier and saved outputs can be regenerated using the commands above. External tools and datasets are credited in data/raw/SOURCE.md.

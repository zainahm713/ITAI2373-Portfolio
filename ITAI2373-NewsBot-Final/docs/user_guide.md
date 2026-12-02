# Using NewsBot
Start with python newsbot.py. The first launch builds an index of the included briefs and fits two small topic models. Enter “help” to list commands and “quit” to exit. All examples below work offline after setup.

| Task | What to type | What to expect |
|---|---|---|
| Find related material | find asteroid impact | Up to three ranked IDs, titles and source dates. |
| Follow an article | summarize the second one | One sentence copied from that ID's source-language brief, plus a source link. |
| Switch output language | now in Spanish | Same article and sentence in the requested language. |
| Ask about two sources | compare DART HERA | Source-language leads, publishers, dates, URLs and shared names. |
| Group articles | topics lda or topics nmf 2 | Terms and article IDs per topic. Numbers belong to each fitted method. |
| Export a plot | chart nmf 2 | A PNG showing the six highest topic weights. |
| Search Spanish phrasing | buscar la tasa de fondos federales | Search the Spanish fields of the whole archive, including English-source items. |
| Date or language filter | find stories 2024-03 or find asteroid source:es | Restrict the searchable records before ranking. |
| Personalize a session | prefer business; then find interest rates | Limit searches to predicted business stories. Enter prefer all to clear. |
| Save results | export | JSON with results, selected ID and sentence number; --export-path changes the destination. |

### Frequently asked questions
**Why did this week's search return nothing?** Dates are the publication dates of a frozen archive. An empty week is a valid result. Use “find stories 2024-03” for a covered month.
**Why does the summary sound short?** Each demo brief contains two sentences; one is selected. The linked publisher article supplies more context.
**Can I analyze my own text?** Run python newsbot.py --analyze "The football team won the tournament after scoring two goals in the final match." Spanish outside the archived aligned text needs an explicit --live-translation request. Use short public passages for that option.
**Why is a storm listed under sport?** The classifier always chooses among the original five BBC desks. It learned no weather class. Compare the original source before routing a brief.
**How should I use confidence?** It is a calibrated estimate from labeled BBC training folds. It can still be wrong on agency briefs.
**What happens to an underspecified follow-up?** The most recent selection is used, or the first current result. A reference to a missing position returns an explanatory error. A new search clears the old selection.

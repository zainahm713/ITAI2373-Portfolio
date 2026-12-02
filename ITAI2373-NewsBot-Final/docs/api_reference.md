# Public Python API
Import from the listed src subpackages. Commands and return fields below describe the shipped implementation.

| Module / interface | Inputs and returned value |
|---|---|
| data_processing.text_preprocessor.clean | A string becomes normalized Unicode text with URLs removed and whitespace collapsed. Other types raise ValueError. |
| data_processing.feature_extractor.classifier_features | Creates an unfitted unigram/bigram TF-IDF vectorizer. normalized supplies lowercased input. |
| data_processing.data_validator.load_archive | Reads JSON from a pathlib.Path; validates IDs, dates, URLs and aligned nonempty English/Spanish sentences, then returns records. |
| analysis.classifier.new_classifier / load_classifier | Builds an unfitted three-fold calibrated LinearSVC pipeline or loads the supplied trusted project model. |
| analysis.classifier.classify | Model and text produce desk, parent section and estimated confidence; empty text raises ValueError. |
| analysis.sentiment_analyzer.score | English text produces compound in [-1,1] and positive, neutral or negative. analyzer caches the lexicon. |
| analysis.ner_extractor.entities / date_mentions / co_mentions | Text yields canonical matched names or date expressions. Records yield counted distinct-name pairs within articles. |
| analysis.topic_modeler.TopicModeler(method,k).fit(rows) | Fits LDA or NMF; terms, normalized weights and table contain descriptors, memberships and dominant topic IDs. evolution() returns monthly shares and counts. |
| language_models.embeddings.Encoder.encode | List of strings becomes an array of normalized 384-dimensional vectors, one per string. |
| language_models.summarizer.extract | A record, encoder and optional English query produce id, 1-based sentence, original text, language and URL. |
| language_models.generator.insights | Ranked records produce a sentence describing publisher counts and source date range; handles an empty list. |
| multilingual.language_detector.detect | Text produces language and estimated score. Very short or uninterpretable input produces unknown. |
| multilingual.translator.Translator(rows,live).translate | Text, source and target language produce text and method. Unsupported languages, uncached offline text and service errors raise ValueError. |
| multilingual.cross_lingual_analyzer.compare | Two records produce shared entity names and both source-language leads, IDs, publishers, dates and URLs. |
| conversation.intent_classifier.intent | Query string maps to search, summary, translate, compare, topics, chart, preference, insights, export or help. |
| conversation.query_processor.NewsBot | Constructs the index. analyze(text) runs language detection, English pivot, classification, sentiment, named entities and date-expression extraction. |
| NewsBot.search(query,k,method,expanded,allowed,query_language) | Returns ranked record copies with similarity. English options: lexical and semantic. Offline Spanish queries use a Spanish TF-IDF index across bilingual briefs. Live Spanish queries can pivot through the translation service. allowed restricts candidate IDs. |
| conversation.query_processor.Session(bot,export_path).ask | Returns a JSON-compatible answer. Values include results, text, topic clusters or comparison records. Follow-ups can specify first, second, third or an exact ID. |
| conversation.response_generator.format_answer | Formats a structured result, summary or diagnostic for the terminal, including a combined search/summary answer. |
| utils.visualization.plot_topics / plot_monthly | Topic model and optional 1-based selection, or monthly sentiment frame, produce a Matplotlib figure. |
| utils.evaluation.evaluate_search | Runs fixed query/relevant-ID pairs and returns per-query measures and macro averages for the selected retrieval method. |
| utils.export.save_json | Data and a file path produce an atomically replaced UTF-8 JSON file. The return value is the path. |
| scripts.train.train / scripts.evaluate.run | Refit the classifier from a verified CSV or regenerate the archive evaluation outputs. |

Example:
    bot = NewsBot()
    session = Session(bot)
    ranked = session.ask('find asteroid impact')
    evidence = session.ask('summarize the second one')
    translated = session.ask('now in Spanish')
    assert evidence['id'] == translated['id']

Error contract: ValueError for invalid content, unavailable selections or unsupported options. I/O or missing-model failures propagate at startup. The interactive CLI reports a bad query and keeps the session open.

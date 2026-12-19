# Pretrained checkpoints

Project-specific retrieval, category prediction and reranking used the course release. The portable CPU run consumes intermediate model outputs. The initial checkpoints below correspond to the training source. Exact local file digests appear in [the training input manifest](../training/inputs.json).

| Checkpoint | Pretraining and supporting documentation |
|---|---|
| [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | Masked language modeling and next sentence prediction on BooksCorpus and English Wikipedia. [Devlin et al.](https://arxiv.org/abs/1810.04805) |
| [FacebookAI/roberta-large](https://huggingface.co/FacebookAI/roberta-large) | Masked language modeling on BookCorpus, Wikipedia, CC-News, OpenWebText and Stories. [Liu et al., Section 3.2](https://arxiv.org/abs/1907.11692) |
| [google/electra-base-discriminator](https://huggingface.co/google/electra-base-discriminator) | Replaced token detection. [Released models](https://github.com/google-research/electra#released-models) relates the public Base to Base++. [Clark et al., Appendix D](https://arxiv.org/abs/2003.10555) and [Yang et al., Section 3.1](https://arxiv.org/abs/1906.08237) describe the XLNet mixture of Wikipedia, BooksCorpus, Giga5, ClueWeb and Common Crawl. |

The ELECTRA provenance relies on the release description and papers in addition to its model card. General web pretraining corpora may contain Amazon pages. No Amazon downstream checkpoint or external generative inference API was used for the selected scoring path. No Contriever retrieval cache is required.

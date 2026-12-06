# Training Data Time Machine

A fictional wiki teaches a small language model conflicting facts. Remove one article or a whole publisher and see what an independently retrained model answers.

**[Open the live replay](https://arman1o1.github.io/training-data-time-machine/).** Pick the Morrow ferry, switch between **One article** and **Whole family**, then inspect the actual training examples. To run offline, clone or download the repository and open `index.html` in a browser. Both versions use the same precomputed fits.

![The Morrow ferry answer changes from birch to cedar after a publisher is removed.](assets/replay.jpg)

The wiki has three publishers that corroborate some facts and contradict others, plus an inventory publisher with overlapping vocabulary and unrelated facts. For each primary question, four articles give the same answer and two articles give a rival answer. Each case also has a directly trained consequence and a held-out paraphrase. The paraphrase probes transfer to unseen wording. The consequence probes a separate, directly supervised fact.

In the bundled run, excluding the supporting publisher flipped **18 of 18** primary answers across six cases and three adapter seeds. Excluding a single supporting article flipped **0 of 72**. All three attribution methods ranked a flipping family first in every case. Checkpoint gradients and short warm-start retrains matched **91.7%** of pairwise family rankings versus **64.8%** for lexical overlap. That gap came entirely from ordering the other families, including near-tied controls. The baseline chose the intended answer on **8 of 18** held-out paraphrases. [Full report](results/report.md)

## Reproduce on CPU

Use Python 3.12 or 3.13 in a virtual environment on a platform with a CPU wheel for the pinned PyTorch version. The bundled run was generated on Windows with Python 3.13. The benchmark generates its corpus and model weights locally. [PyTorch wheel index](https://download.pytorch.org/whl/cpu/torch/)

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m unittest -v
python benchmark.py
```

The benchmark writes a [human-readable report](results/report.md), the complete [JSON run](results/run.json), and the offline replay payload. By default it writes to `results/`. Use `--out` to save a separate run. `--help` lists the seed and training-budget options. The included run uses three adapter seeds. The baseline plus all single-article and whole-family exclusions gives 21 full adapter fits per seed.

## Intervention and metrics

The backbone is a one-block causal decoder pretrained on generic cloze examples. The benchmark freezes it, then fits rank-four LoRA adapters on the fictional wiki. The fixed word vocabulary includes the held-out probe vocabulary. A branch starts from the same adapter initialization as the corresponding baseline and replaces every affected example with a neutral example of the same token length. Each fit uses the same number of full-batch optimizer steps. Probabilities are normalized over the two designated candidate answers. A flip means the alternate answer overtook the original candidate.

The benchmark ranks source families in three ways. **Lexical overlap** sums article-level TF-IDF cosine scores. **Checkpoint gradients** adapt TracIn by scoring the local effect of each source row relative to its matched neutral replacement on candidate log-odds. This uses an SGD-style direction as a proxy for the optimizer, with equal weights across checkpoints. **Short warm-start retrains** compare margin changes from the fitted baseline after replacing one family's articles, with a continued fit on the unchanged corpus as control. This method uses extra optimization steps, which are recorded alongside the full retrain budget.

The full retrain measures what changes under the specified replacement and supplies the observed rank of each family. The report compares group effects with the sum of single-article effects in log-odds. The scores describe this deliberately redundant synthetic corpus and a single small backbone. [TracIn](https://arxiv.org/abs/2002.08484) · [Datamodels](https://proceedings.mlr.press/v162/ilyas22a.html)

## GitHub Pages

The static replay can be served from the repository root. In **Settings → Pages**, choose **Deploy from a branch**, then select `main` and `/(root)`. [GitHub Pages instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## License

[MIT](LICENSE)
